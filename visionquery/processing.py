import hashlib
import json
from itertools import islice
from pathlib import Path
from threading import RLock
from time import perf_counter
from uuid import uuid4

import psutil

from .schemas import Observation
from .semantic import ClipEncoder, VectorIndex, normalize
from .video import EXTENSIONS, frames, inspect
from .vision import ByteTrack, PoseAssociation, YoloDetector


class MissingVideo(KeyError):
    pass


class Processor:
    def __init__(
        self,
        settings,
        db,
        detector_factory=YoloDetector,
        tracker_factory=ByteTrack,
        encoder_factory=ClipEncoder,
    ):
        self.settings, self.db = settings, db
        self.detector_factory, self.tracker_factory, self.encoder_factory = (
            detector_factory,
            tracker_factory,
            encoder_factory,
        )
        self.models = {}
        self.model_lock = RLock()
        self.video_locks = [RLock() for _ in range(32)]

    def video_lock(self, video_id):
        return self.video_locks[int(hashlib.sha256(video_id.encode()).hexdigest()[:4], 16) % 32]

    def video(self, video_id):
        row = self.db.one("SELECT * FROM videos WHERE id=?", (video_id,))
        if row is None:
            raise MissingVideo(video_id)
        return row

    def ingest(self, file, name):
        suffix = Path(name).suffix.lower()
        if suffix not in EXTENSIONS:
            raise ValueError("Choose an MP4, AVI, MOV, or MKV file")
        root = self.settings.data_dir / "uploads"
        root.mkdir(exist_ok=True)
        video_id = uuid4().hex
        temp = root / f"{video_id}.part"
        target = root / f"{video_id}{suffix}"
        try:
            sha = hashlib.sha256()
            size = 0
            with temp.open("xb") as handle:
                while chunk := file.read(1024 * 1024):
                    size += len(chunk)
                    if size > self.settings.max_upload_mb * 1024 * 1024:
                        raise ValueError("The upload exceeds the configured size limit")
                    sha.update(chunk)
                    handle.write(chunk)
            digest = sha.hexdigest()
            existing = self.db.one("SELECT * FROM videos WHERE sha256=?", (digest,))
            if existing:
                return dict(existing, duplicate=True)
            metadata = inspect(temp)
            if not 0 < metadata["duration"] <= self.settings.max_duration:
                raise ValueError("Video duration is outside the configured limit")
            temp.rename(target)
            with self.db.connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO videos(id,sha256,name,path,width,height,fps,duration) VALUES (?,?,?,?,?,?,?,?)
                    ON CONFLICT(sha256) DO NOTHING
                    """,
                    (
                        video_id,
                        digest,
                        Path(name).name,
                        str(target.resolve()),
                        metadata["width"],
                        metadata["height"],
                        metadata["fps"],
                        metadata["duration"],
                    ),
                )
                video = dict(conn.execute("SELECT * FROM videos WHERE sha256=?", (digest,)).fetchone())
                inserted = bool(cursor.rowcount)
            if not inserted:
                target.unlink(missing_ok=True)
            return dict(video, duplicate=not inserted)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        finally:
            temp.unlink(missing_ok=True)

    def fingerprint(self, options, start, end):
        models = [self.settings.detector, self.settings.pose]
        if options.backend == "onnx":
            models.extend(
                str(self.settings.artifact_dir / f"{Path(model).stem}-{options.resolution}.onnx")
                for model in models[:]
            )
        elif options.backend == "openvino":
            for model in models[:]:
                models.extend(
                    str(path)
                    for path in sorted(
                        self.settings.artifact_dir.glob(
                            f"{Path(model).stem}-{options.resolution}_openvino_model/*"
                        )
                    )
                )
        stats = [(name, Path(name).stat().st_mtime_ns if Path(name).is_file() else None) for name in models]
        fingerprint = (
            4,
            options.model_dump(),
            stats,
            self.settings.model_revision,
            self.settings.tracking.model_dump(),
            self.settings.rules.model_dump(),
            self.settings.clip_model,
            self.settings.clip_revision,
            start,
            end,
        )
        return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()

    def encoder(self):
        if "clip" not in self.models:
            self.models.clear()
            self.models["clip"] = self.encoder_factory(self.settings)
        return self.models["clip"]

    def detector(self, options, fingerprint, *, pose=False):
        self.models.pop("clip", None)
        key = ("pose" if pose else "detect", fingerprint)
        if key not in self.models:
            for previous in list(self.models):
                if previous[0] == key[0] or options.profile == "tracks":
                    del self.models[previous]
            self.models[key] = self.detector_factory(options, self.settings, pose=pose)
        return self.models[key]

    def process(
        self,
        video_id,
        options,
        *,
        start=0.0,
        end=None,
        progress=lambda *_: None,
        cancel=lambda: None,
        force=False,
    ):
        with self.video_lock(video_id):
            video = self.video(video_id)
            end = video["duration"] if end is None else min(end, video["duration"])
            fingerprint = self.fingerprint(options, start, end)
            hit = self.db.one(
                """SELECT * FROM runs WHERE video_id=? AND fingerprint=? AND status='complete'
                                  ORDER BY rowid DESC LIMIT 1""",
                (video_id, fingerprint),
            )
            if hit and not force:
                cancel()
                progress(1, "Cached features")
                return dict(hit, cached=True)
            run_id = uuid4().hex
            self.db.execute(
                "INSERT INTO runs(id, video_id, fingerprint, profile, status, options) "
                "VALUES (?,?,?,?,'running',?)",
                (run_id, video_id, fingerprint, options.profile, options.model_dump_json()),
            )
            index_path = self.settings.data_dir / f"{run_id}.faiss"
            try:
                start_clock = perf_counter()
                proc = psutil.Process()
                start_cpu = sum(proc.cpu_times()[:2])
                peak = proc.memory_info().rss
                sample_fps = options.semantic_fps if options.profile == "semantic" else options.tracking_fps
                source = frames(Path(video["path"]), sample_fps, start, end, cancel=cancel)
                counts = 0
                with self.model_lock:
                    compile_key = self.fingerprint(options, 0, None)
                    if options.profile == "semantic":
                        model = self.encoder()
                        pose, tracker = None, None
                    else:
                        self.models.pop("clip", None)
                        person_only = options.profile == "pose" and options.class_ids == [0]
                        model = self.detector(options, compile_key, pose=person_only)
                        pose = (
                            self.detector(options, compile_key, pose=True)
                            if (options.profile == "pose" and not person_only)
                            else None
                        )
                        tracker = self.tracker_factory(self.settings.tracking, sample_fps)
                        association = PoseAssociation(
                            self.settings.rules.keypoint_confidence, self.settings.rules.max_gap
                        )
                    index = None
                    segment = []
                    batch_size = options.batch_size if options.backend == "torch" else 1
                    while batch := list(islice(source, batch_size)):
                        cancel()
                        if tracker is None:
                            vectors = normalize(model.images([frame.image for frame in batch]))
                            if index is None:
                                index = VectorIndex(index_path, vectors.shape[1])
                            refs = [
                                (idx, frame.time, frame.time, frame.time, "frame")
                                for idx, frame in zip(index.add(vectors), batch)
                            ]
                            for frame, vector in zip(batch, vectors):
                                if segment and frame.time - segment[0][0] >= 3:
                                    refs.append(self.add_segment(index, segment))
                                    segment.clear()
                                segment.append((frame.time, vector))
                            self.write_refs(run_id, refs)
                        else:
                            images = [frame.image for frame in batch]
                            predicted = model.predict(images)
                            poses = pose.predict(images) if pose else [[] for _ in batch]
                            observations = []
                            for frame, items, people_poses in zip(batch, predicted, poses, strict=True):
                                tracker.update(items, frame.time, frame.image.shape[:2])
                                if pose:
                                    association.update(
                                        [
                                            item
                                            for item in items
                                            if item.track_id is not None and item.label == "person"
                                        ],
                                        people_poses,
                                        frame.time,
                                    )
                                elif person_only:
                                    # Stabilize the keypoints from the same detections used by ByteTrack.
                                    association.update(
                                        [item for item in items if item.track_id is not None],
                                        items,
                                        frame.time,
                                    )
                                observations.append(Observation(frame.id, frame.time, items))
                            self.db.write_observations(run_id, observations)
                        counts += len(batch)
                        peak = max(peak, proc.memory_info().rss)
                        progress(
                            min(0.99, (batch[-1].time - start) / max(0.001, end - start)),
                            "Extracting features",
                        )
                    if not counts:
                        raise ValueError("No timestamped frames were decoded in the requested interval")
                    if index is not None:
                        if segment:
                            self.write_refs(run_id, [self.add_segment(index, segment)])
                        index.save()
                    elif hasattr(tracker, "statuses"):
                        with self.db.connect() as conn:
                            conn.execute("UPDATE tracks SET status='ended' WHERE run_id=?", (run_id,))
                            conn.executemany(
                                "UPDATE tracks SET status=? WHERE run_id=? AND track_id=?",
                                (
                                    (status, run_id, track_id)
                                    for track_id, status in tracker.statuses().items()
                                ),
                            )
                cancel()
                elapsed = perf_counter() - start_clock
                metrics = dict(
                    seconds=elapsed,
                    frames=counts,
                    frames_per_second=counts / elapsed,
                    sampled_peak_rss_bytes=peak,
                    mean_process_cpu_percent=100 * (sum(proc.cpu_times()[:2]) - start_cpu) / elapsed,
                    device=getattr(model, "device", "CPU"),
                    start_time=start,
                    end_time=end,
                )
                # YOLO may download weights on first use, so record the resolved fingerprint.
                self.db.execute(
                    "UPDATE runs SET status='complete', metrics=?, fingerprint=? WHERE id=?",
                    (json.dumps(metrics), self.fingerprint(options, start, end), run_id),
                )
                progress(1, "Complete")
                return dict(id=run_id, metrics=json.dumps(metrics), cached=False)
            except BaseException:
                index_path.unlink(missing_ok=True)
                self.db.execute("DELETE FROM runs WHERE id=?", (run_id,))
                raise

    @staticmethod
    def add_segment(index, segment):
        import numpy as np

        start, end = segment[0][0], segment[-1][0]
        (index_id,) = index.add(np.mean([vector for _, vector in segment], axis=0, keepdims=True))
        midpoint = (start + end) / 2
        representative = min(segment, key=lambda item: abs(item[0] - midpoint))[0]
        return index_id, start, end, representative, "segment"

    def write_refs(self, run_id, refs):
        with self.db.connect() as conn:
            for index_id, start, end, representative, kind in refs:
                segment = conn.execute(
                    """INSERT INTO segments(run_id,start_time,end_time,representative_time,
                    kind) VALUES (?,?,?,?,?)""",
                    (run_id, start, end, representative, kind),
                )
                conn.execute(
                    "INSERT INTO embedding_refs VALUES (?,?,?)", (run_id, index_id, segment.lastrowid)
                )
