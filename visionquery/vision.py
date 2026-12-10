"""Replaceable model adapters and isolated ByteTrack sessions."""

import os
from collections import defaultdict
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Protocol

import cv2
import numpy as np

from .config import ProcessOptions, Settings
from .exports import ExportedYolo
from .schemas import Box, Detection

TRACK_LOCK = Lock()


class Detector(Protocol):
    device: str

    def predict(self, images: list[np.ndarray]) -> list[list[Detection]]: ...


def iou(a: Box, b: Box) -> float:
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / total if total > 0 else 0


def center(box: Box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


class YoloDetector:
    def __init__(self, options: ProcessOptions, settings: Settings, *, pose=False):
        config_dir = settings.data_dir / "ultralytics"
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(settings.cpu_threads)
        cv2.setNumThreads(settings.cpu_threads)
        self.options = options
        self.pose = pose
        weights = settings.pose if pose else settings.detector
        self.device = "CPU"
        self.exported = None
        if options.backend == "torch":
            Path(weights).parent.mkdir(parents=True, exist_ok=True)
            self.model = YOLO(weights, task="pose" if pose else "detect")
        else:
            self.exported = ExportedYolo(weights, options, settings, pose)
            self.device = self.exported.device

    def predict(self, images):
        if self.exported is not None:
            return self.exported.predict(images)
        classes = [0] if self.pose else self.options.class_ids
        results = self.model.predict(
            images,
            imgsz=self.options.resolution,
            conf=self.options.confidence,
            iou=self.options.iou,
            classes=classes,
            verbose=False,
            device="cpu",
        )
        predictions = []
        for result in results:
            boxes = result.boxes.data.cpu().numpy()
            joints = result.keypoints.data.cpu().numpy() if self.pose and result.keypoints is not None else []
            predictions.append(
                [
                    Detection(
                        tuple(map(float, row[:4])),
                        int(row[5]),
                        result.names[int(row[5])],
                        float(row[4]),
                        pose=joints[index].tolist() if len(joints) else [],
                    )
                    for index, row in enumerate(boxes)
                ]
            )
        return predictions


class ByteTrack:
    """Run one ByteTrack instance per class to prevent cross-class reassociation."""

    def __init__(self, settings, fps):
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.basetrack import BaseTrack
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.tracker_type, self.box_type, self.base_type = BYTETracker, Boxes, BaseTrack
        self.options = SimpleNamespace(**settings.model_dump())
        self.fps = fps
        self.trackers = {}
        self.counter = 0
        self.last_time = None

    def update(self, detections, timestamp, shape):
        by_class = defaultdict(list)
        for item in detections:
            by_class[item.class_id].append(item)
        missing = 0 if self.last_time is None else max(0, round((timestamp - self.last_time) * self.fps) - 1)
        self.last_time = timestamp
        with TRACK_LOCK:
            for class_id in sorted(self.trackers.keys() | by_class.keys()):
                if class_id not in self.trackers:
                    tracker = self.tracker_type(self.options, frame_rate=self.fps)
                    tracker.max_time_lost = max(1, tracker.max_time_lost)
                    self.trackers[class_id] = tracker
                tracker = self.trackers[class_id]
                self.base_type._count = self.counter
                items = by_class[class_id]
                for _ in range(min(missing, tracker.max_time_lost + 2)):
                    tracker.update(self.box_type(np.empty((0, 6), dtype=np.float32), shape))
                data = np.asarray(
                    [(*item.box, item.confidence, item.class_id) for item in items], dtype=np.float32
                ).reshape(-1, 6)
                tracks = tracker.update(self.box_type(data, shape))
                self.counter = self.base_type._count
                matches = sorted(
                    (
                        (iou(item.box, track[:4]), index, int(track[4]))
                        for track in tracks
                        for index, item in enumerate(items)
                    ),
                    reverse=True,
                )
                assigned = set()
                for overlap, index, track_id in matches:
                    if overlap >= 0.15 and items[index].track_id is None and track_id not in assigned:
                        items[index].track_id = track_id
                        assigned.add(track_id)
        return detections

    def statuses(self):
        return {
            row.track_id: status
            for tracker in self.trackers.values()
            for status, rows in (("lost", tracker.lost_stracks), ("active", tracker.tracked_stracks))
            for row in rows
        }


class PoseAssociation:
    def __init__(self, confidence, max_gap):
        self.confidence, self.max_gap = confidence, max_gap
        self.previous = {}

    def update(self, people, poses, timestamp):
        self.previous = {
            key: value for key, value in self.previous.items() if timestamp - value[0] <= self.max_gap
        }
        matches = []
        for i, person in enumerate(people):
            prior = self.previous.get(person.track_id)
            for j, pose in enumerate(poses):
                overlap = iou(person.box, pose.box)
                if overlap >= 0.25:
                    temporal = iou(prior[1], pose.box) if prior else 0
                    matches.append((overlap + 0.15 * temporal, i, j))
        used_people, used_poses = set(), set()
        for _, i, j in sorted(matches, reverse=True):
            if i in used_people or j in used_poses:
                continue
            person, pose = people[i], poses[j]
            prior = self.previous.get(person.track_id)
            person.pose = [
                (0.7 * x + 0.3 * old[0], 0.7 * y + 0.3 * old[1], conf)
                if conf >= self.confidence and old[2] >= self.confidence
                else (x, y, conf)
                for (x, y, conf), old in zip(pose.pose, prior[2] if prior else [(0, 0, 0)] * len(pose.pose))
            ]
            self.previous[person.track_id] = (timestamp, person.box, person.pose)
            used_people.add(i)
            used_poses.add(j)


def devices():
    try:
        from openvino import Core

        return Core().available_devices
    except (ImportError, RuntimeError):
        return []
