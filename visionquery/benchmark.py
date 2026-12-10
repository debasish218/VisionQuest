from collections import Counter
from statistics import mean
from threading import Event, Thread
from time import perf_counter
from typing import Literal

import psutil
from pydantic import Field

from .config import SettingsModel
from .schemas import Mode, QueryRequest, Status
from .vision import iou


class TruthTrack(SettingsModel):
    track_id: str
    time: float
    box: tuple[float, float, float, float]


class Case(SettingsModel):
    request: QueryRequest
    expected: Literal["detected", "not_detected", "uncertain"]
    intervals: list[tuple[float, float]] = Field(default_factory=list)
    tracks: list[TruthTrack] = Field(default_factory=list)
    case_id: str = ""


class BenchmarkRequest(SettingsModel):
    cases: list[Case] = Field(min_length=1, max_length=100)
    modes: list[Mode] = Field(default_factory=lambda: list(Mode), min_length=1, max_length=3)
    backends: list[Literal["torch", "onnx", "openvino"]] = Field(
        default_factory=lambda: ["torch"], min_length=1, max_length=3
    )
    devices: list[Literal["CPU", "GPU"]] = Field(default_factory=lambda: ["CPU"], min_length=1, max_length=2)
    profile_backends: bool = True


def temporal_iou(a, b):
    intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    span = max(a[1], b[1]) - min(a[0], b[0])
    return intersection / span if span else float(a == b)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def track_quality(truth, observations, tolerance=0.10):
    from scipy.optimize import linear_sum_assignment

    pairs = Counter()
    true_counts, predicted_counts = Counter(), Counter()
    pending = sorted({item.time for item in truth})
    grouped = {time: [item for item in truth if item.time == time] for time in pending}
    iterator = iter(observations)
    previous, following = None, next(iterator, None)
    for timestamp in pending:
        while following is not None and following.time <= timestamp:
            previous, following = following, next(iterator, None)
        candidates = [obs for obs in (previous, following) if obs is not None]
        closest = min(candidates, key=lambda obs: abs(obs.time - timestamp), default=None)
        expected = grouped[timestamp]
        actual = (
            []
            if closest is None or abs(closest.time - timestamp) > tolerance
            else [
                detection
                for detection in closest.detections
                if detection.track_id is not None and detection.label == "person"
            ]
        )
        true_counts.update(item.track_id for item in expected)
        predicted_counts.update(item.track_id for item in actual)
        if actual:
            scores = [[iou(gt.box, detection.box) for detection in actual] for gt in expected]
            matches = [[score if score >= 0.5 else 0 for score in row] for row in scores]
            left, right = linear_sum_assignment(matches, maximize=True)
            for i, j in zip(left, right):
                if scores[i][j] >= 0.5:
                    pairs[expected[i].track_id, actual[j].track_id] += 1
    idtp = 0
    if predicted_counts:
        matrix = [[pairs[a, b] for b in predicted_counts] for a in true_counts]
        left, right = linear_sum_assignment(matrix, maximize=True)
        idtp = sum(matrix[i][j] for i, j in zip(left, right))
    return dict(
        idf1=ratio(2 * idtp, sum(true_counts.values()) + sum(predicted_counts.values())),
        annotated_frames=len(pending),
    )


class ResourceSampler:
    def __init__(self, server_pid=None):
        self.roots = [psutil.Process()]
        if server_pid is not None:
            self.roots.append(psutil.Process(server_pid))
        self.peak = 0
        self.first_cpu = {}
        self.last_cpu = {}
        self.stopped = Event()
        self.thread = Thread(target=self.run, daemon=True)

    def sample(self, initial=False):
        children = []
        for process in self.roots[1:]:
            try:
                children.extend(process.children(recursive=True))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        rss = 0
        for process in {process.pid: process for process in [*self.roots, *children]}.values():
            try:
                key = (process.pid, process.create_time())
                cpu = sum(process.cpu_times()[:2])
                self.first_cpu.setdefault(key, cpu if initial else 0)
                self.last_cpu[key] = cpu
                rss += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self.peak = max(self.peak, rss)

    def run(self):
        while not self.stopped.wait(0.1):
            self.sample()

    def __enter__(self):
        self.sample(initial=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join()
        self.sample()

    def cpu_percent(self, wall):
        return 100 * sum(self.last_cpu[key] - initial for key, initial in self.first_cpu.items()) / wall


def evaluate(engine, spec, progress=lambda *_: None, cancel=lambda: None, *, server_pid=None):
    cases = spec.cases
    processor = engine.processor
    result_rows, backend_rows = [], []
    work = [
        (backend, device)
        for backend in spec.backends
        for device in spec.devices
        if device == "CPU" or backend == "openvino"
    ]
    total = len(cases) * (len(spec.modes) + len(work) * spec.profile_backends)
    completed = 0
    for case in cases:
        processor.video(case.request.video_id)
        case_options = case.request.processing or engine.settings.processing
        for backend, device in work if spec.profile_backends else []:
            cancel()
            options = case_options.model_copy(
                update={"backend": backend, "device": device, "profile": "tracks"}
            )
            row = dict(case=case.case_id, backend=backend, requested_device=device)
            try:
                run = processor.process(case.request.video_id, options, force=True, cancel=cancel)
                import json

                row.update(json.loads(run["metrics"]))
                if case.tracks:
                    row.update(track_quality(case.tracks, processor.db.observations(run["id"])))
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                row["error"] = str(error)
            backend_rows.append(row)
            completed += 1
            progress(completed / total, "Profiling backends")
        for mode in spec.modes:
            cancel()
            start = perf_counter()
            request = case.request.model_copy(
                update={
                    "mode": mode,
                    "provider": "none" if mode == Mode.cv else case.request.provider,
                }
            )
            with ResourceSampler(server_pid if request.provider == "ollama" else None) as resources:
                answer = engine.answer(request, evidence=True)
            wall = perf_counter() - start
            stages = [item for item in answer.execution_trace if "seconds" in item]
            preprocessing = sum(item["seconds"] for item in stages if not item.get("cached"))
            cpu_percent = resources.cpu_percent(wall)
            predictions = [(item.start_time, item.end_time) for item in answer.events if not item.uncertain]
            nearest = [
                max(predictions, key=lambda pair: temporal_iou(pair, truth)) if predictions else None
                for truth in case.intervals
            ]
            ious = [
                temporal_iou(truth, predicted) if predicted is not None else 0.0
                for truth, predicted in zip(case.intervals, nearest)
            ]
            errors = [
                abs(truth[0] - predicted[0])
                for truth, predicted, overlap in zip(case.intervals, nearest, ious)
                if predicted is not None and overlap > 0
            ]
            usage = list(answer.usage.values())
            result_rows.append(
                dict(
                    case=case.case_id,
                    video_id=request.video_id,
                    query=request.query,
                    mode=mode,
                    provider=request.provider,
                    query_id=answer.query_id,
                    expected=case.expected,
                    predicted=answer.status,
                    answer=answer.answer,
                    temporal_ious=ious,
                    matched_start_errors_seconds=errors,
                    predicted_intervals=predictions,
                    expected_intervals=case.intervals,
                    query_response_seconds=wall,
                    preprocessing_seconds=preprocessing,
                    query_excluding_preprocessing_seconds=max(0, wall - preprocessing),
                    end_to_end_seconds=wall,
                    sampled_peak_rss_bytes=max(
                        [resources.peak, *[item.get("sampled_peak_rss_bytes", 0) for item in stages]]
                    ),
                    mean_process_cpu_percent=cpu_percent,
                    resource_scope="app_and_ollama" if server_pid and request.provider == "ollama" else "app",
                    frames_processed=sum(item.get("frames", 0) for item in stages if not item.get("cached")),
                    api_calls=sum(item["calls"] for item in usage),
                    input_tokens=sum(item["input_tokens"] for item in usage),
                    output_tokens=sum(item["output_tokens"] for item in usage),
                    cache_hits=sum(item["cache_hits"] for item in usage),
                    estimated_api_cost_usd=(
                        sum(
                            item["estimated_cost_usd"]
                            for item in usage
                            if item["estimated_cost_usd"] is not None
                        )
                        if any(item["estimated_cost_usd"] is not None for item in usage)
                        else None
                    ),
                )
            )
            completed += 1
            progress(completed / total, "Evaluating queries")
    summaries = {}
    for mode in spec.modes:
        rows = [row for row in result_rows if row["mode"] == mode]
        genuine_positives = [row for row in rows if row["expected"] == Status.detected]
        genuine_negatives = [row for row in rows if row["expected"] == Status.not_detected]
        tp = sum(row["predicted"] == Status.detected for row in genuine_positives)
        fp = sum(row["predicted"] == Status.detected for row in genuine_negatives)
        tn = sum(row["predicted"] == Status.not_detected for row in genuine_negatives)
        fn = len(genuine_positives) - tp
        ious = [value for row in rows for value in row["temporal_ious"]]
        errors = [value for row in rows for value in row["matched_start_errors_seconds"]]
        summaries[mode] = dict(
            cases=len(rows),
            accuracy=ratio(sum(row["predicted"] == row["expected"] for row in rows), len(rows)),
            precision=ratio(tp, tp + fp),
            recall=ratio(tp, tp + fn),
            f1=ratio(2 * tp, 2 * tp + fp + fn),
            false_positive_rate=ratio(fp, len(genuine_negatives)),
            false_negative_rate=ratio(fn, len(genuine_positives)),
            true_positives=tp,
            true_negatives=tn,
            false_positives=fp,
            missed_positives=fn,
            mean_temporal_iou=mean(ious) if ious else None,
            mean_matched_start_error_seconds=mean(errors) if errors else None,
            abstentions=sum(
                row["predicted"] in {Status.uncertain, Status.unsupported, Status.error} for row in rows
            ),
            mean_end_to_end_seconds=mean(row["end_to_end_seconds"] for row in rows),
        )
    return dict(summary=summaries, cases=result_rows, backend_profiles=backend_rows)
