"""Explainable temporal rules. Coordinates are measured in image space."""

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations, product
from math import acos, degrees, dist
from statistics import mean, median
from typing import Protocol

import numpy as np

from .schemas import Activity, Event, Observation
from .vision import center, iou


def joint(person, index, confidence):
    if len(person.pose) <= index or person.pose[index][2] < confidence:
        return None
    return tuple(person.pose[index][:2])


def angle(a, b, c):
    if None in (a, b, c):
        return None
    u, v = np.subtract(a, b), np.subtract(c, b)
    denominator = np.linalg.norm(u) * np.linalg.norm(v)
    return degrees(acos(float(np.clip(np.dot(u, v) / denominator, -1, 1)))) if denominator else None


def midpoint(a, b):
    return tuple((x + y) / 2 for x, y in zip(a, b)) if a is not None and b is not None else None


def body(person, confidence):
    shoulder = midpoint(joint(person, 5, confidence), joint(person, 6, confidence))
    hip = midpoint(joint(person, 11, confidence), joint(person, 12, confidence))
    return shoulder, hip


def height(person):
    return max(1, person.box[3] - person.box[1])


def normalized_pose(person, confidence):
    _, hip = body(person, confidence)
    root = hip if hip is not None else center(person.box)
    return [
        (None if p is None else ((p[0] - root[0]) / height(person), (p[1] - root[1]) / height(person)))
        for p in (joint(person, i, confidence) for i in range(17))
    ]


@dataclass
class Signal:
    ids: tuple[int, ...]
    explanation: str
    features: dict
    uncertain: bool = False
    heuristic_score: float | None = None


class ActivityDetector(Protocol):
    def step(self, frame: Observation, people: dict, histories: dict) -> list[Signal]: ...


class Handshake:
    def __init__(self, rules):
        self.rules = rules
        self.contacts = {}

    def step(self, frame, people, histories):
        rules = self.rules
        time = frame.time
        self.contacts = {
            key: value for key, value in self.contacts.items() if time - value[-1][0] <= rules.max_gap
        }
        for ids in combinations(sorted(people), 2):
            a, b = (people[key] for key in ids)
            scale = mean([height(a), height(b)])
            separation = dist(center(a.box), center(b.box)) / scale
            if separation > 1.4:
                continue
            best = None
            for sa, sb in product(range(2), repeat=2):
                wrists = (
                    joint(a, 9 + sa, rules.keypoint_confidence),
                    joint(b, 9 + sb, rules.keypoint_confidence),
                )
                elbows = (
                    joint(a, 7 + sa, rules.keypoint_confidence),
                    joint(b, 7 + sb, rules.keypoint_confidence),
                )
                shoulders = (
                    joint(a, 5 + sa, rules.keypoint_confidence),
                    joint(b, 5 + sb, rules.keypoint_confidence),
                )
                hips = body(a, rules.keypoint_confidence)[1], body(b, rules.keypoint_confidence)[1]
                if any(point is None for point in (*wrists, *elbows, *shoulders)):
                    continue
                distance = dist(*wrists) / scale
                if distance > rules.handshake_distance:
                    continue
                arms = [angle(s, e, w) for s, e, w in zip(shoulders, elbows, wrists)]
                if any(value is None for value in arms):
                    continue
                height_ok = all(
                    s[1] - 0.05 * scale <= w[1] <= (h[1] if h else s[1] + 0.35 * scale) + 0.13 * scale
                    for w, s, h in zip(wrists, shoulders, hips)
                )
                span = max(1, dist(*shoulders))
                toward = all(
                    np.dot(np.subtract(wrists[i], shoulders[i]), np.subtract(shoulders[1 - i], shoulders[i]))
                    / span
                    > 0.04 * scale
                    for i in range(2)
                )
                arms_ok = (
                    min(arms) >= 75 and min(dist(s, w) for s, w in zip(shoulders, wrists)) > 0.12 * scale
                )
                facing_proxy = separation > 0.22 and iou(a.box, b.box) < 0.5 and toward
                object_near = any(
                    obj.label != "person"
                    and obj.box[3] - obj.box[1] < 0.55 * scale
                    and dist(center(obj.box), midpoint(*wrists)) <= 0.2 * scale
                    for obj in frame.detections
                )
                # A frontal embrace can obscure the arms. For a handshake candidate, require
                # extended arms in a compact image-space contact area even after bodies turn.
                orientation = arms_ok and facing_proxy
                compact = distance <= 0.65 * rules.handshake_distance
                previous = self.contacts.get((*ids, sa, sb))
                if not (orientation or compact or previous):
                    continue
                score = distance + 0.04 * (not height_ok) + 0.04 * (not arms_ok) - 0.08 * bool(previous)
                candidate = (score, distance, sa, sb, wrists, height_ok, orientation, arms_ok, object_near)
                if best is None or score < best[0]:
                    best = candidate
            if best is None:
                if separation < 0.65 and not all(p.pose for p in (a, b)):
                    yield Signal(
                        ids,
                        "People are close, but the pose evidence is incomplete.",
                        {"separation_body_heights": separation},
                        True,
                    )
                continue
            _, distance, sa, sb, wrists, height_ok, orientation, extended, object_near = best
            if distance > 0.8 * rules.handshake_distance and not orientation:
                continue
            key = (*ids, sa, sb)
            contact = self.contacts.setdefault(key, deque())
            contact.append((time, wrists, distance, orientation, extended, object_near))
            while time - contact[0][0] > rules.handshake_window:
                contact.popleft()
            first = contact[0][0]
            if time - first < rules.handshake_duration or len(contact) < 3:
                continue
            histories_a = {t: p for t, p in histories[ids[0]] if first - rules.handshake_window <= t < first}
            histories_b = {t: p for t, p in histories[ids[1]] if first - rules.handshake_window <= t < first}
            approach = any(
                dist(center(histories_a[t].box), center(histories_b[t].box)) / scale - separation > 0.12
                for t in histories_a.keys() & histories_b.keys()
            )
            positions = np.array([sample[1] for sample in contact])
            delta = np.diff(positions, axis=0)
            shared_motion = np.logical_and(
                delta[:, 0, 1] * delta[:, 1, 1] > 1, np.abs(delta[:, 0, 1] - delta[:, 1, 1]) < scale * 0.08
            )
            wrist_travel = float(np.abs(delta[shared_motion, :, 1]).mean(axis=1).sum() / scale)
            inward_history = any(sample[3] for sample in contact)
            arms_extended = sum(sample[4] for sample in contact) >= 0.75 * len(contact)
            compact_contact = median(sample[2] for sample in contact) <= 0.65 * rules.handshake_distance
            handoff_possible = any(sample[5] for sample in contact)
            features = dict(
                contact_start=first,
                wrist_distance_body_heights=distance,
                inward_arm_orientation=inward_history,
                compact_contact=compact_contact,
                approach=approach,
                synchronized_vertical_travel=wrist_travel,
                object_near_hands=handoff_possible,
            )
            coordinated = wrist_travel >= rules.contact_motion
            reached_together = approach and compact_contact and inward_history
            criteria = {
                "hand_height": height_ok,
                "extended_arms": arms_extended,
                "compact_contact": compact_contact,
                "inward_arm_orientation": inward_history,
                "approach_or_coordinated_motion": approach or coordinated,
                "no_nearby_detected_object": not handoff_possible,
            }
            features["criteria"] = criteria
            score = sum(criteria.values()) / len(criteria)
            if (
                height_ok
                and arms_extended
                and not handoff_possible
                and (reached_together or coordinated and (inward_history or compact_contact))
            ):
                explanation = (
                    "The people drew closer, extended their arms inward, and maintained close wrist contact."
                    if reached_together
                    else "Both arms extend and the wrists move together during sustained close contact."
                )
                yield Signal(ids, explanation, features, heuristic_score=score)
            else:
                if not height_ok:
                    explanation = (
                        "The hands are outside typical handshake height. A different gesture is plausible."
                    )
                elif handoff_possible:
                    explanation = "An object is visible near the hands. A handoff is plausible."
                elif not inward_history:
                    explanation = "Body overlap or arm direction makes the contact ambiguous."
                else:
                    explanation = "The wrists stay close, with insufficient synchronized motion to identify a handshake."
                yield Signal(ids, explanation, features, True, score)


class PersonMotion:
    def __init__(self, activity, rules, region, dimensions, objects):
        self.activity, self.rules, self.region = activity, rules, region
        self.width, self.height = dimensions
        self.objects = objects

    def step(self, frame, people, histories):
        for track_id, person in people.items():
            history = histories[track_id]
            if len(history) < 2:
                continue
            t, prior = history[-2]
            gap = frame.time - t
            if gap > self.rules.max_gap:
                continue
            result = self.classify(person, prior, history, frame)
            if result:
                explanation, features = result
                yield Signal((track_id,), explanation, features)

    def classify(self, person, prior, history, frame):
        activity = self.activity
        c = self.rules.keypoint_confidence
        if activity in (Activity.entering, Activity.leaving):

            def inside(item):
                x = center(item.box)[0] / self.width
                y = item.box[3] / self.height
                return self.region.x1 <= x <= self.region.x2 and self.region.y1 <= y <= self.region.y2

            was_inside, is_inside = inside(prior), inside(person)
            if was_inside != is_inside and is_inside == (activity == Activity.entering):
                return "The tracked person's foot position crossed the selected region boundary.", {
                    "crossing_time": frame.time
                }
            return None
        if activity == Activity.carrying:
            for obj in frame.detections:
                if obj.label == "person" or (self.objects and obj.label not in self.objects):
                    continue
                if obj.track_id is None or len(history) < 3:
                    continue
                old = self.object_previous.get(obj.track_id)
                if old is None or frame.time - old[0] > self.rules.max_gap:
                    continue
                oc, pc = center(obj.box), center(person.box)
                old_offset = np.subtract(center(old[1].box), center(prior.box))
                offset_change = float(np.linalg.norm(np.subtract(np.subtract(oc, pc), old_offset)))
                near = iou(person.box, obj.box) > 0.03 or dist(oc, pc) < 0.42 * height(person)
                wrist = [joint(person, index, c) for index in (9, 10)]
                beside_hand = any(point and dist(oc, point) < 0.24 * height(person) for point in wrist)
                worn = obj.label in {"backpack", "handbag", "tie"} and near
                if near and (beside_hand or worn) and offset_change < 0.13 * height(person):
                    return "A tracked object stays close to the body or hand across frames.", {
                        "object": obj.label,
                        "object_track_id": obj.track_id,
                        "offset_change_body_heights": offset_change / height(person),
                    }
            return None
        older = next(((t, p) for t, p in reversed(history) if frame.time - t >= 0.45), None)
        if older is None:
            return None
        t, old = older
        dt = frame.time - t
        speed = dist(center(person.box), center(old.box)) / (mean([height(person), height(old)]) * dt)
        shoulder, hip = body(person, c)
        old_shoulder, old_hip = body(old, c)
        if shoulder is None or hip is None:
            return None
        lean = abs(shoulder[0] - hip[0]) / max(1, dist(shoulder, hip))
        normalized = normalized_pose(person, c)
        joints = [angle(normalized[11 + i], normalized[13 + i], normalized[15 + i]) for i in range(2)]
        valid = [k for k in joints if k is not None]
        feet = [point for point in normalized[15:17] if point is not None]
        if activity == Activity.falling and old_shoulder and old_hip and dt <= 1.1:
            descent = (hip[1] - old_hip[1]) / height(old)
            old_lean = abs(old_shoulder[0] - old_hip[0]) / max(1, dist(old_shoulder, old_hip))
            if descent > 0.22 and lean > 0.65 and old_lean < 0.5:
                return "The hips dropped rapidly as the torso rotated toward horizontal.", {
                    "hip_drop_body_heights": descent,
                    "torso_horizontal_component": lean,
                    "transition_start": t,
                }
        if activity == Activity.sitting and valid and min(valid) < 120 and lean < 0.55 and speed < 0.45:
            return "A bent knee and upright, relatively stationary torso suggest sitting.", {
                "knee_angles": valid
            }
        if activity == Activity.standing and valid and min(valid) > 155 and lean < 0.4 and speed < 0.3:
            return "An upright torso and extended legs remain relatively stationary.", {"knee_angles": valid}
        if activity in (Activity.walking, Activity.running) and len(feet) == 2:
            old_pose = normalized_pose(old, c)
            prior_feet = old_pose[15:17]
            if None in prior_feet:
                return None
            relative_motion = sum(dist(a, b) for a, b in zip(feet, prior_feet))
            running = speed >= self.rules.running_speed
            if (
                relative_motion > 0.07
                and speed >= self.rules.walking_speed
                and running == (activity == Activity.running)
            ):
                return "The track translates while the feet move relative to the hips.", {
                    "body_heights_per_second": speed,
                    "relative_foot_motion": relative_motion,
                }
        return None


class Approach:
    def __init__(self, rules):
        self.rules = rules

    def step(self, frame, people, histories):
        for ids in combinations(sorted(people), 2):
            a, b = [people[key] for key in ids]
            scale = mean([height(a), height(b)])
            now = dist(center(a.box), center(b.box)) / scale
            older = [{t: p for t, p in histories[key] if 0.45 <= frame.time - t <= 1.2} for key in ids]
            shared = older[0].keys() & older[1].keys()
            if shared and now < 2:
                t = min(shared)
                previous = dist(center(older[0][t].box), center(older[1][t].box)) / scale
                if previous - now > 0.25:
                    yield Signal(
                        ids,
                        "The separation between two tracked people decreased.",
                        {"distance_decrease_body_heights": previous - now, "transition_start": t},
                    )


def detect_activity(activity, observations, rules, region=None, dimensions=(1, 1), objects=()):
    if activity == Activity.handshake:
        detector = Handshake(rules)
    elif activity == Activity.approaching:
        detector = Approach(rules)
    else:
        detector = PersonMotion(activity, rules, region, dimensions, objects)
        detector.object_previous = {}
    history = defaultdict(deque)
    last = {}
    active = {}
    events = []
    samples = eligible = 0
    anatomy_required = activity not in (Activity.entering, Activity.leaving, Activity.approaching)
    single_transition = activity in (Activity.entering, Activity.leaving, Activity.falling)
    for frame in observations:
        samples += 1
        people = {p.track_id: p for p in frame.detections if p.label == "person" and p.track_id is not None}
        for key in list(last):
            if frame.time - last[key] > max(rules.handshake_window * 2, 2.0):
                del last[key], history[key]
        for key, person in people.items():
            items = history[key]
            items.append((frame.time, person))
            last[key] = frame.time
            while frame.time - items[0][0] > max(rules.handshake_window * 2, 2.0):
                items.popleft()
        valid_pose = sum(
            sum(conf >= rules.keypoint_confidence for _, _, conf in p.pose) >= 6 for p in people.values()
        )
        eligible += not people or valid_pose >= min(len(people), 2) or not anatomy_required
        for key in list(active):
            if frame.time - active[key][0].end_time > rules.max_gap:
                event, hits = active.pop(key)
                if (
                    single_transition
                    or event.uncertain
                    or (hits >= 2 and event.end_time - event.start_time >= 0.2)
                ):
                    events.append(event)
        for signal in detector.step(frame, people, history):
            key = (signal.ids, signal.uncertain)
            if key not in active:
                start = signal.features.get(
                    "contact_start", signal.features.get("transition_start", frame.time)
                )
                active[key] = (
                    Event(
                        activity=activity,
                        start_time=start,
                        end_time=frame.time,
                        track_ids=list(signal.ids),
                        explanation=signal.explanation,
                        uncertain=signal.uncertain,
                        evidence_timestamps=sorted({start, frame.time}),
                        supporting_features=signal.features,
                        heuristic_score=signal.heuristic_score,
                    ),
                    0,
                )
            event, hits = active[key]
            event.end_time = frame.time
            if len(event.evidence_timestamps) == 1:
                event.evidence_timestamps.append(frame.time)
            else:
                event.evidence_timestamps[-1] = frame.time
            event.supporting_features = signal.features
            if signal.heuristic_score is not None:
                event.heuristic_score = signal.heuristic_score
            active[key] = event, hits + 1
        if isinstance(detector, PersonMotion) and activity == Activity.carrying:
            detector.object_previous = {
                p.track_id: (frame.time, p)
                for p in frame.detections
                if p.track_id is not None and p.label != "person"
            }
    events.extend(
        event
        for event, hits in active.values()
        if single_transition or event.uncertain or (hits >= 2 and event.end_time - event.start_time >= 0.2)
    )
    definite = [event for event in events if not event.uncertain]
    events = [
        event
        for event in events
        if not event.uncertain
        or not any(
            event.track_ids == other.track_ids
            and event.start_time <= other.end_time
            and other.start_time <= event.end_time
            for other in definite
        )
    ]
    return sorted(events, key=lambda event: event.start_time), eligible / samples if samples else 0
