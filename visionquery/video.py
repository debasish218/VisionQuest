"""FFmpeg-backed streaming media and evidence rendering."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from .schemas import Observation

EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
SKELETON = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


@dataclass
class Frame:
    id: int
    time: float
    image: np.ndarray


def origin(stream):
    return (stream.start_time or 0) * stream.time_base


def inspect(path: Path) -> dict:
    with av.open(str(path)) as source:
        stream = next(iter(source.streams.video), None)
        if stream is None:
            raise ValueError("The file has no video stream")
        first = next(source.decode(stream), None)
        if first is None or first.pts is None:
            raise ValueError("The video has no decodable timestamped frames")
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration
            else (source.duration / av.time_base if source.duration else None)
        )
        if duration is None or duration <= 0:
            last = first
            for frame in source.decode(stream):
                if frame.time is not None:
                    last = frame
            duration = float(last.time - origin(stream) + (last.duration or 1) * stream.time_base)
        return dict(
            width=first.width,
            height=first.height,
            duration=duration,
            fps=float(stream.average_rate) if stream.average_rate else None,
        )


def frames(path: Path, fps=None, start=0.0, end=None, *, seek=True, cancel=None):
    """Use presentation timestamps. Convert only selected frames to arrays."""
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        base = origin(stream)
        if start and seek:
            try:
                source.seek(int((start + base) / stream.time_base), stream=stream, backward=True)
            except av.FFmpegError:
                # Some demuxers cannot seek. Reopen to reset the decode cursor.
                yield from frames(path, fps, start, end, seek=False, cancel=cancel)
                return
        next_sample = start
        last = -1.0
        for index, raw in enumerate(source.decode(stream)):
            if cancel:
                cancel()
            if raw.pts is None:
                continue
            timestamp = float(raw.pts * raw.time_base - base)
            if timestamp < start or timestamp <= last:
                continue
            if end is not None and timestamp > end:
                break
            if fps and timestamp + 1e-8 < next_sample:
                continue
            yield Frame(index, timestamp, raw.to_ndarray(format="bgr24"))
            last = timestamp
            if fps:
                slot = int((timestamp - start) * fps + 1e-7) + 1
                next_sample = start + slot / fps


def annotate(image, observation: Observation, trails=None):
    image = image.copy()
    for item in observation.detections:
        track = item.track_id
        color = (
            (50, 200, 90)
            if track is None
            else (50 + track * 79 % 206, 50 + track * 37 % 206, 50 + track * 103 % 206)
        )
        x1, y1, x2, y2 = map(int, item.box)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        track_label = f" #{track}" if track is not None else ""
        cv2.putText(
            image,
            f"{item.label}{track_label} {item.confidence:.2f}",
            (x1, max(16, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            color,
            2,
            cv2.LINE_AA,
        )
        joints = {idx: (int(x), int(y)) for idx, (x, y, conf) in enumerate(item.pose) if conf >= 0.35}
        for a, b in SKELETON:
            if a in joints and b in joints:
                cv2.line(image, joints[a], joints[b], color, 2)
        for position in joints.values():
            cv2.circle(image, position, 3, (0, 235, 255), -1)
        if trails and track in trails and len(trails[track]) > 1:
            cv2.polylines(image, [np.asarray(trails[track], dtype=np.int32)], False, color, 2)
    return image


def encode_clip(path: Path, target: Path, start: float, end: float, *, transform=None):
    """Write a browser-playable silent clip, preserving VFR timing inside the clip."""
    time_base = Fraction(1, 90_000)
    count = 0
    previous_pts = -1
    with av.open(str(target), "w", options={"movflags": "+faststart"}) as output:
        stream = output.add_stream("libx264", rate=30)
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = time_base
        stream.options = {"preset": "ultrafast", "crf": "23"}
        for item in frames(path, start=start, end=end):
            if transform:
                item = transform(item)
            if count == 0:
                height, width = item.image.shape[:2]
                scale = min(1, 960 / max(width, height))
                stream.width = max(2, int(width * scale) // 2 * 2)
                stream.height = max(2, int(height * scale) // 2 * 2)
                first_time = item.time
            image = cv2.resize(item.image, (stream.width, stream.height))
            raw = av.VideoFrame.from_ndarray(image, format="bgr24")
            raw.pts = max(previous_pts + 1, round((item.time - first_time) / time_base))
            raw.time_base = time_base
            previous_pts = raw.pts
            for packet in stream.encode(raw):
                output.mux(packet)
            count += 1
        if count == 0:
            return False
        for packet in stream.encode():
            output.mux(packet)
    return True


def contact_sheet(samples: list[tuple[float, bytes]]) -> bytes:
    """Pack ordered, indexed VLM frames into a single image with visible labels."""
    columns = 1 if len(samples) == 1 else 2 if len(samples) <= 6 else 3 if len(samples) <= 12 else 4
    rows = (len(samples) + columns - 1) // columns
    width, height, header = 320, 190, 24
    sheet = np.full((rows * (height + header), columns * width, 3), 22, dtype=np.uint8)
    for index, (timestamp, jpeg) in enumerate(samples):
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode a VLM contact sheet frame")
        h, w = image.shape[:2]
        scale = min(width / w, height / h)
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
        row, col = divmod(index, columns)
        left, top = col * width, row * (height + header)
        x, y = left + (width - w) // 2, top + header + (height - h) // 2
        sheet[y : y + h, x : x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        cv2.putText(
            sheet,
            f"Frame {index}   {timestamp:.2f}s",
            (left + 6, top + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    ok, jpeg = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise ValueError("Could not encode the VLM contact sheet")
    return jpeg.tobytes()
