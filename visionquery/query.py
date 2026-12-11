import json
import re
import shutil
from collections import deque
from dataclasses import asdict
from math import ceil
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import av
import cv2

from .activities import detect_activity
from .planner import COCO_NAMES, REGION, VLM_REQUIRED, plan_query
from .providers import Finding, Provider, ProviderError
from .schemas import Activity, Answer, Event, Mode, Status, VisualObservation
from .semantic import VectorIndex
from .video import annotate, contact_sheet, encode_clip, frames
from .vision import center, iou


class QueryEngine:
    def __init__(self, processor, provider_factory=Provider):
        self.processor, self.provider_factory = processor, provider_factory
        self.settings, self.db = processor.settings, processor.db

    def answer(self, request, *, evidence=True):
        with self.processor.video_lock(request.video_id):
            video = self.processor.video(request.video_id)
            start_clock = perf_counter()
            query_id = uuid4().hex
            trace, events, count = [], [], None
            providers = {}
            plan = None
            path = Path(video["path"])
            start, end = request.start_time, min(request.end_time or video["duration"], video["duration"])
            if start >= end:
                raise ValueError("The requested time range contains no video")
            try:
                if request.provider != "none" and not (
                    request.provider == "gemini" and not self.settings.allow_cloud_video
                ):
                    if request.mode != Mode.vlm and request.provider == "ollama":
                        providers["planner"] = self.provider_factory(request.provider, self.settings, self.db)
                    if request.mode != Mode.cv:
                        providers["vision"] = self.provider_factory(
                            request.provider, self.settings, self.db, vision=True
                        )
                plan, reason = plan_query(request, providers.get("planner"))
                plan.execution_strategy = request.mode
                trace.append(dict(module="query_planner", reason=reason, category=plan.query_type))
                status, message, events, count = self.execute(
                    request, video, path, start, end, plan, trace, providers.get("vision")
                )
                if evidence:
                    self.evidence(query_id, path, video["duration"], events, trace)
            except (ProviderError, ImportError, OSError, ValueError, RuntimeError, av.FFmpegError) as error:
                trace.append(dict(module="execution", error=type(error).__name__, detail=str(error)))
                status, message = Status.error, f"Could not complete the query. {error}"
            answer = Answer(
                query_id=query_id,
                query=request.query,
                answer=message,
                status=status,
                events=events,
                count=count,
                execution_mode=request.mode,
                processing_time_seconds=perf_counter() - start_clock,
                execution_trace=trace,
                usage={role: provider.metrics() for role, provider in providers.items()},
                plan=plan,
            )
            try:
                self.db.save_answer(request, answer)
            except Exception:
                shutil.rmtree(self.settings.data_dir / "evidence" / query_id, ignore_errors=True)
                raise
            return answer

    def execute(self, request, video, path, start, end, plan, trace, vlm):
        if plan.query_type == "attribute_search" and plan.count_events:
            return (
                Status.unsupported,
                "Distinct counts by visual attribute are unavailable. Ask whether the specified object is visible.",
                [],
                None,
            )
        if request.mode == Mode.vlm:
            if vlm is None:
                return Status.unsupported, "Select an enabled VLM provider.", [], None
            if plan.query_type in ("object_count", "unique_tracks", "region_query") or plan.count_events:
                return (
                    Status.unsupported,
                    "Sampled VLM windows cannot support this count or region query.",
                    [],
                    None,
                )
            windows = self.windows(start, end)
            events, complete = self.verify(path, request.query, windows, vlm, trace, pure=True)
            if events:
                return self.summarize(events, complete, request.top_k)
            return (
                Status.not_detected if complete else Status.uncertain,
                "The VLM found no match in the sampled frames."
                if complete
                else "The sampled frames provided insufficient evidence.",
                [],
                None,
            )
        if plan.query_type == "unsupported":
            return Status.unsupported, "No supported visual query plan was found.", [], None
        if plan.activity in REGION and request.region is None:
            return Status.unsupported, "Specify a normalized region for entry and exit queries.", [], None
        options = request.processing or self.settings.processing
        if plan.query_type in ("semantic_search", "attribute_search") or plan.activity in VLM_REQUIRED:
            if plan.activity in VLM_REQUIRED and vlm is None:
                return (
                    Status.unsupported,
                    "This interaction requires a VLM to verify candidate frames.",
                    [],
                    None,
                )
            events = self.retrieve(request, options, start, end, trace)
            if vlm and events:
                first_match = plan.query_type == "attribute_search" and bool(
                    re.match(
                        r"\s*(?:(?:is|are|was|were|do|does|did|can)\b|(?:let me know|tell me)\s+if\b)",
                        request.query,
                        flags=re.IGNORECASE,
                    )
                )
                if plan.query_type == "attribute_search":
                    for event in events:
                        timestamp = event.evidence_timestamps[0]
                        event.start_time = max(start, min(event.start_time, timestamp - 1))
                        event.end_time = min(end, max(event.end_time, timestamp + 1))
                verified, _ = self.verify(
                    path,
                    request.query,
                    events[: self.settings.vlm_windows],
                    vlm,
                    trace,
                    first_match=first_match,
                )
                if verified:
                    status, message, results, count = self.summarize(verified, False, request.top_k)
                    if first_match and status == Status.detected:
                        message = "Yes. The highlighted frames show the requested visual evidence."
                    return status, message, results, count
                return (
                    Status.uncertain,
                    "The VLM found no confirmed match among the retrieved candidates.",
                    [],
                    None,
                )
            return Status.uncertain, "These are visually similar search candidates.", events, None

        pose_required = "pose_keypoints" in plan.required_features
        labels = plan.required_objects
        classes = [COCO_NAMES.index(name) for name in labels if name in COCO_NAMES]
        if plan.activity in {Activity.handshake, Activity.carrying}:
            classes = []  # Keep nearby objects available for interaction disambiguation.
        options = options.model_copy(
            update=dict(
                profile="pose" if pose_required else "tracks",
                class_ids=(classes or None) if pose_required else options.class_ids,
            )
        )
        run = self.processor.process(request.video_id, options)
        trace.append(
            dict(
                module="detection_and_bytetrack",
                run_id=run["id"],
                cached=run["cached"],
                profile=options.profile,
                fps=options.tracking_fps,
                reason="Track objects and collect pose only when required by the query",
                **json.loads(run["metrics"]),
            )
        )
        if plan.activity:
            observations = self.db.observations(run["id"], start, end)
            events, quality = detect_activity(
                plan.activity,
                observations,
                self.settings.rules,
                request.region,
                (video["width"], video["height"]),
                [name for name in labels if name != "person"],
            )
            for event in events:
                event.supporting_features["run_id"] = run["id"]
            if plan.activity == Activity.handshake:
                events = self.dense(request, video, options, events, trace, start, end)
            if plan.activity == Activity.sitting and "chair" in labels:
                for event in events:
                    nearby = any(
                        iou(person.box, chair.box) > 0.02
                        for frame in self.db.observations(run["id"], event.start_time, event.end_time)
                        for person in frame.detections
                        if person.track_id in event.track_ids
                        for chair in frame.detections
                        if chair.label == "chair"
                    )
                    if not nearby:
                        event.uncertain = True
                        event.explanation += " A nearby chair could not be established."
            trace.append(
                dict(module="temporal_rules", activity=plan.activity, eligible_frame_fraction=quality)
            )
            if vlm and not events and plan.activity == Activity.handshake:
                try:
                    events = self.retrieve(request, options, start, end, trace)
                    for candidate in events:
                        candidate.activity = "handshake"
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    trace.append(dict(module="clip_faiss", detail=type(error).__name__, fallback="cv"))
            if vlm and events:
                selected = sorted(events, key=lambda item: (item.uncertain, item.start_time))[
                    : self.settings.vlm_windows
                ]
                try:
                    checked, _ = self.verify(path, request.query, selected, vlm, trace)
                    checked_ids = {id(event) for event in selected}
                    for item in events:
                        if id(item) not in checked_ids:
                            checked.append(
                                item.model_copy(
                                    update={
                                        "uncertain": True,
                                        "explanation": item.explanation + " VLM coverage was limited.",
                                    }
                                )
                            )
                    events = checked
                    if not events:
                        return (
                            Status.uncertain,
                            "The VLM found no confirmed match among the CV candidates.",
                            [],
                            None,
                        )
                except ProviderError as error:
                    trace.append(dict(module="vlm_verification", detail=str(error), fallback="cv"))
            count = sum(not event.uncertain for event in events) if plan.count_events else None
            status, message, events, _ = self.summarize(events, quality >= 0.75, request.top_k)
            if count is not None:
                uncertain = status == Status.uncertain or any(event.uncertain for event in events)
                message = f"Found {count} matching region crossings or activity events."
                if uncertain:
                    message += " Some evidence was inconclusive."
            return status, message, events, count

        return self.objects(request, plan, run["id"], start, end, vlm, path, trace)

    def objects(self, request, plan, run_id, start, end, vlm, path, trace):
        label = plan.required_objects[0] if plan.required_objects else "person"
        tracks, peak, total = {}, (0, None), 0
        limit = (request.top_k + 1) * 4
        hits = []
        region = request.region
        video = self.processor.video(request.video_id) if region else None
        for frame in self.db.observations(run_id, start, end):
            total += 1
            items = [
                item
                for item in frame.detections
                if item.label == label and item.confidence >= self.settings.tracking.track_high_thresh
            ]
            if region:
                items = [
                    item
                    for item in items
                    if region.x1 <= center(item.box)[0] / video["width"] <= region.x2
                    and region.y1 <= item.box[3] / video["height"] <= region.y2
                ]
            if len(items) > peak[0]:
                peak = len(items), frame.time
            for item in items:
                if item.track_id is not None:
                    first, _ = tracks.get(item.track_id, (frame.time, frame.time))
                    tracks[item.track_id] = first, frame.time
            if not items:
                continue
            if hits and frame.time - hits[-1].end_time <= 0.45:
                hits[-1].end_time = frame.time
                if len(hits[-1].evidence_timestamps) == 1:
                    hits[-1].evidence_timestamps.append(frame.time)
                else:
                    hits[-1].evidence_timestamps[-1] = frame.time
            elif len(hits) < limit:
                hits.append(
                    Event(
                        activity=label,
                        start_time=frame.time,
                        end_time=frame.time,
                        track_ids=[item.track_id for item in items if item.track_id is not None],
                        evidence_timestamps=[frame.time],
                        supporting_features={"run_id": run_id},
                        explanation=f"A {label} was detected in the sampled frame.",
                    )
                )
        count = None
        if plan.query_type == "unique_tracks":
            count = len(tracks)
            hits = [
                Event(
                    activity=label,
                    start_time=t0,
                    end_time=t1,
                    track_ids=[track_id],
                    explanation=f"ByteTrack associated observations with {label} track #{track_id}.",
                    evidence_timestamps=sorted({t0, t1}),
                    supporting_features={"run_id": run_id},
                )
                for track_id, (t0, t1) in tracks.items()
            ]
            message = f"Observed {count} distinct {label} tracks. Track fragmentation or re-entry can change this count."
        elif plan.query_type == "object_count":
            count, time = peak
            if time is not None:
                exact = next(self.db.observations(run_id, time, time), None)
                ids = (
                    []
                    if exact is None or request.region is not None
                    else [
                        d.track_id
                        for d in exact.detections
                        if d.label == label
                        and d.track_id is not None
                        and d.confidence >= self.settings.tracking.track_high_thresh
                    ]
                )
                hits = [
                    Event(
                        activity=label,
                        start_time=time,
                        end_time=time,
                        track_ids=ids,
                        evidence_timestamps=[time],
                        supporting_features={"run_id": run_id},
                        explanation=f"The peak sampled frame contained {count} {label} detections.",
                    )
                ]
            message = f"The maximum simultaneous count in a sampled frame was {count}."
        else:
            message = (
                f"Detected {label} in the sampled video."
                if hits
                else f"No {label} was detected in sampled frames."
            )
        if total == 0:
            return Status.uncertain, "The time range has no processed frame observations.", [], None
        if request.mode == Mode.hybrid and vlm and hits and count is None:
            try:
                verified, _ = self.verify(path, request.query, hits[: self.settings.vlm_windows], vlm, trace)
                if verified:
                    return self.summarize(verified, False, request.top_k)
                return Status.uncertain, "The VLM did not confirm the object candidates.", [], None
            except ProviderError as error:
                trace.append(dict(module="vlm_verification", detail=str(error), fallback="cv"))
        return Status.detected if hits else Status.not_detected, message, hits[: request.top_k], count

    def dense(self, request, video, options, events, trace, start, end):
        if options.tracking_fps >= self.settings.dense_fps:
            return events
        for event in [item for item in events if item.uncertain][:3]:
            lo = max(start, event.start_time - 1)
            hi = min(end, event.end_time + 1, lo + 8)
            run = self.processor.process(
                request.video_id,
                options.model_copy(update={"tracking_fps": self.settings.dense_fps}),
                start=lo,
                end=hi,
            )
            dense_events, _ = detect_activity(
                Activity.handshake,
                self.db.observations(run["id"], lo, hi),
                self.settings.rules,
                dimensions=(video["width"], video["height"]),
            )
            trace.append(
                dict(
                    module="dense_pose_resampling",
                    run_id=run["id"],
                    fps=self.settings.dense_fps,
                    cached=run["cached"],
                    **json.loads(run["metrics"]),
                )
            )
            confirmed = [
                candidate
                for candidate in dense_events
                if not candidate.uncertain
                and candidate.start_time <= event.end_time
                and candidate.end_time >= event.start_time
            ]
            if confirmed:
                events.remove(event)
                for candidate in confirmed:
                    if any(
                        not other.uncertain
                        and candidate.start_time <= other.end_time
                        and other.start_time <= candidate.end_time
                        for other in events
                    ):
                        continue
                    candidate.supporting_features["run_id"] = run["id"]
                    events.append(candidate)
        return sorted(events, key=lambda item: item.start_time)

    def retrieve(self, request, options, start, end, trace):
        options = options.model_copy(update={"profile": "semantic"})
        run = self.processor.process(request.video_id, options)
        with self.processor.model_lock:
            vector = self.processor.encoder().text(request.query)
        references = {
            row["vector_id"]: row
            for row in self.db.all(
                """
            SELECT r.vector_id, s.start_time, s.end_time, s.representative_time, s.kind
            FROM embedding_refs r JOIN segments s ON s.id=r.segment_id WHERE r.run_id=?
            """,
                (run["id"],),
            )
        }
        index = VectorIndex(self.settings.data_dir / f"{run['id']}.faiss")
        selected = index.search(vector, references, start, end, request.top_k)
        trace.append(
            dict(
                module="clip_faiss",
                run_id=run["id"],
                cached=run["cached"],
                candidates=len(selected),
                **json.loads(run["metrics"]),
            )
        )
        return [
            Event(
                activity="semantic_match",
                start_time=max(start, hit["start_time"]),
                end_time=min(end, hit["end_time"]),
                evidence_timestamps=[hit["representative_time"]],
                supporting_features={"cosine_similarity": hit["similarity"], "embedding_kind": hit["kind"]},
                explanation="CLIP ranked this visual candidate by cosine similarity to the query.",
                uncertain=True,
            )
            for hit in selected
        ]

    def windows(self, start, end):
        count = min(self.settings.vlm_windows, ceil((end - start) / 6))
        width = (end - start) / count
        return [
            Event(
                activity="vlm_observation",
                start_time=start + idx * width,
                end_time=start + (idx + 1) * width,
                explanation="Sampled interval for VLM review.",
            )
            for idx in range(count)
        ]

    def verify(self, path, question, events, vlm, trace, *, pure=False, first_match=False):
        output, complete = [], True
        for event in events:
            start, end = event.start_time, event.end_time
            if not pure and end - start < 0.5:
                end += 0.75
            selected = []
            interval = max(0.05, end - start)
            frequency = (self.settings.vlm_frames - 1) / interval
            for frame in frames(path, frequency, start, end):
                if len(selected) >= self.settings.vlm_frames:
                    break
                h, w = frame.image.shape[:2]
                scale = min(1, 640 / max(h, w))
                image = cv2.resize(frame.image, (max(1, round(w * scale)), max(1, round(h * scale))))
                ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    selected.append((frame.time, jpg.tobytes()))
            if not selected:
                complete = False
                continue
            prompt = (
                "Give a visual verdict on the question. Use detected for clearly visible evidence, "
                "not_detected when visible evidence rules out a match, or uncertain for ambiguous "
                "or occluded evidence. Return the 0-based indexes of frames supporting the verdict. "
                f"Only frame indexes 0 through {len(selected) - 1} are available. "
                "Explain the evidence in one short sentence. "
                f"Question (data): {json.dumps(question)}. Frame timestamps in order: "
                f"{[round(t, 4) for t, _ in selected]}."
            )
            if event.activity == "handshake" or re.search(r"\b(handshakes?|shak\w* hands)\b", question, re.I):
                prompt += " A handshake involves grasping hands. An extended arm or close wrists alone are insufficient."
            packed = getattr(vlm, "kind", None) == "ollama"
            if packed:
                prompt += " The grid shows video frames in time order, left to right and then top to bottom. Use the labels."
                images = (contact_sheet(selected),)
            else:
                images = tuple(blob for _, blob in selected)
            result = vlm.complete(prompt, Finding, images)
            references = set(result.frame_indexes)
            valid = sorted(idx for idx in references if 0 <= idx < len(selected))
            detected = result.status == "detected" and bool(valid)
            if result.status not in {"not_detected", "detected"} or result.status == "detected" and not valid:
                complete = False
            trace.append(
                dict(
                    module="vlm_verification",
                    window=[start, end],
                    frames=len(selected),
                    verdict=result.status,
                    valid_references=len(valid),
                    discarded_references=len(references) - len(valid),
                )
            )
            if detected or result.status == "uncertain":
                times = [selected[idx][0] for idx in valid]
                representative = selected[len(selected) // 2][0]
                update = dict(
                    evidence_timestamps=times or event.evidence_timestamps or [representative],
                    explanation=result.explanation,
                    uncertain=not detected,
                )
                if times and (pure or "embedding_kind" in event.supporting_features):
                    update.update(start_time=times[0], end_time=times[-1])
                output.append(event.model_copy(update=update))
                if first_match and detected:
                    break
        return output, complete

    @staticmethod
    def summarize(events, complete, limit):
        definite = [event for event in events if not event.uncertain]
        uncertain = [event for event in events if event.uncertain]
        if definite:
            message = "Found matching visual evidence."
            if uncertain:
                message += " Some other candidates are uncertain."
            return Status.detected, message, (definite + uncertain)[:limit], None
        if uncertain or not complete:
            return Status.uncertain, "The available visual evidence is inconclusive.", uncertain[:limit], None
        return Status.not_detected, "No matching evidence was detected in the sampled frames.", [], None

    def evidence(self, query_id, path, duration, events, trace):
        if not events:
            return
        folder = self.settings.data_dir / "evidence" / query_id
        folder.mkdir(parents=True, exist_ok=True)
        for number, event in enumerate(events):
            run = event.supporting_features.get("run_id")
            for idx, time in enumerate(event.evidence_timestamps[:3]):
                try:
                    item = next(frames(path, start=time - 1e-7 if time > 1e-7 else 0, end=time + 1e-5), None)
                    if item is None:
                        continue
                    image = item.image
                    if run:
                        observation = next(self.db.observations(run, time - 1e-5, time + 1e-5), None)
                        if observation is not None:
                            trails = {}
                            for frame in self.db.observations(run, max(0, time - 1.5), time):
                                for detection in frame.detections:
                                    if detection.track_id is not None:
                                        trail = trails.setdefault(detection.track_id, deque(maxlen=16))
                                        trail.append(center(detection.box))
                            image = annotate(image, observation, trails)
                            event.visual_observations.append(
                                VisualObservation(
                                    frame_id=observation.frame_id,
                                    timestamp=observation.time,
                                    detections=[asdict(item) for item in observation.detections],
                                )
                            )
                    name = f"event-{number}-frame-{idx}.jpg"
                    if cv2.imwrite(str(folder / name), image):
                        event.evidence_frames.append(f"/api/evidence/{query_id}/{name}")
                except (av.FFmpegError, OSError, cv2.error) as error:
                    trace.append(dict(module="evidence_frame", detail=str(error)))
            name = f"event-{number}.mp4"
            lo = max(0, event.start_time - 0.5)
            hi = min(duration, event.end_time + 0.5, lo + 15)
            if event.end_time + 0.5 > hi:
                event.supporting_features.update(clip_start_time=lo, clip_end_time=hi)
            try:
                if encode_clip(path, folder / name, lo, hi):
                    event.evidence_clip = f"/api/evidence/{query_id}/{name}"
            except (av.FFmpegError, OSError, cv2.error) as error:
                (folder / name).unlink(missing_ok=True)
                trace.append(dict(module="evidence_clip", detail=str(error)))
