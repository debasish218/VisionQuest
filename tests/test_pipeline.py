from fractions import Fraction
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionquery.activities import detect_activity
from visionquery.api import create_app
from visionquery.config import Rules, Settings
from visionquery.jobs import JobQueue
from visionquery.planner import deterministic
from visionquery.processing import Processor
from visionquery.schemas import Detection, Observation
from visionquery.video import frames


def make_video(path: Path):
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=25)
        stream.width = stream.height = 128
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for pts in (0, 60, 200, 410, 680, 850, 1100):
            raw = av.VideoFrame.from_ndarray(np.zeros((128, 128, 3), dtype=np.uint8), format="bgr24")
            raw.pts, raw.time_base = pts, Fraction(1, 1000)
            for packet in stream.encode(raw):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


class FixtureDetector:
    device = "CPU"

    def __init__(self, options, settings, *, pose=False):
        self.pose = pose

    def predict(self, images):
        return [[Detection((20.0, 12.0, 62.0, 112.0), 0, "person", 0.9)] for _ in images]


class FixtureTracker:
    def __init__(self, settings, fps):
        pass

    def update(self, detections, timestamp, shape):
        for item in detections:
            item.track_id = 1
        return detections


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path / "data")
    with TestClient(
        create_app(
            settings,
            lambda cfg, db: Processor(
                cfg,
                db,
                detector_factory=FixtureDetector,
                tracker_factory=FixtureTracker,
            ),
        )
    ) as test_client:
        yield test_client


def wait_job(client, job_id):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        row = client.get(f"/api/jobs/{job_id}").json()
        if row["status"] not in {"running", "queued"}:
            return row
        sleep(0.02)
    pytest.fail("Job did not finish")


def test_vfr_and_upload_query_evidence(client, tmp_path):
    path = tmp_path / "vfr.mp4"
    make_video(path)
    timestamps = [item.time for item in frames(path)]
    assert timestamps == pytest.approx([0, 0.06, 0.2, 0.41, 0.68, 0.85, 1.1], abs=0.001)
    assert [item.time for item in frames(path, fps=4)] == pytest.approx([0, 0.41, 0.68, 0.85, 1.1])
    files = {"file": ("vfr.mp4", path.read_bytes(), "video/mp4")}
    video = client.post("/api/videos/upload", files=files)
    assert video.status_code == 201, video.text
    video_id = video.json()["id"]
    assert "path" not in video.json()
    assert client.get(f"/api/videos/{video_id}/preview").headers["content-type"] == "video/mp4"
    assert client.post("/api/videos/upload", files=files).json()["duplicate"]
    job = client.post(f"/api/videos/{video_id}/process").json()
    completed = wait_job(client, job["id"])
    assert completed["status"] == "complete", completed
    second = client.post(f"/api/videos/{video_id}/process").json()
    assert wait_job(client, second["id"])["result"]["cached"]
    q = client.post("/api/query", json={"video_id": video_id, "query": "How many unique people appeared?"})
    assert q.status_code == 200, q.text
    answer = q.json()
    assert answer["status"] == "detected", answer
    assert answer["count"] == 1
    event = answer["events"][0]
    assert event["track_ids"] == [1]
    assert client.get(event["evidence_frames"][0]).headers["content-type"] == "image/jpeg"
    assert event["visual_observations"][0]["detections"][0]["class_id"] == 0
    assert client.get(f"/api/videos/{video_id}/frame?time=0").headers["content-type"] == "image/jpeg"
    handshake = client.post(
        "/api/query", json={"video_id": video_id, "query": "Are two people shaking hands?"}
    )
    assert handshake.status_code == 200
    assert handshake.json()["status"] == "uncertain"
    clip = client.get(event["evidence_clip"])
    assert clip.status_code == 200
    assert clip.headers["content-type"] == "video/mp4"
    assert client.get(f"/api/query/{answer['query_id']}").json() == answer
    assert client.get(f"/api/videos/{video_id}/tracks?history=true").json()["tracks"][0]["observations"]
    assert client.get(f"/api/videos/{video_id}/timeline").json()["events"]
    assert client.delete(f"/api/videos/{video_id}").status_code == 200
    assert client.get(event["evidence_clip"]).status_code == 404


def test_bad_upload_and_query_validation(client):
    assert client.post("/api/videos/upload", files={"file": ("bad.mp4", b"bad")}).status_code == 422
    assert client.post("/api/query", json={"video_id": "x", "query": "  "}).status_code == 422
    assert client.get("/api/videos/missing").status_code == 404


def test_cancel_running_job():
    started = Event()
    queue = JobQueue(1, 1)

    def work(progress, cancel):
        started.set()
        while True:
            cancel()
            sleep(0.01)

    try:
        job_id = queue.submit("test", work)["id"]
        assert started.wait(2)
        queue.get(job_id, cancel=True)
        deadline = monotonic() + 2
        while monotonic() < deadline and queue.get(job_id)["status"] != "cancelled":
            sleep(0.02)
        assert queue.get(job_id)["status"] == "cancelled"
    finally:
        queue.close()


def test_plan_and_handshake_temporal_evidence():
    assert deterministic("How many people entered the room?").activity == "entering"
    assert deterministic("Are two people shaking hands?").minimum_people == 2
    assert deterministic("Is anyone carrying a backpack?").required_objects == ["person", "backpack"]
    assert deterministic("When did two people exchange an object?").activity == "object_exchange"
    assert deterministic("Is someone sitting on a chair?").required_objects == ["person", "chair"]

    def observations(wrist_motion, elevated=False):
        for idx in range(13):
            y = 45 + wrist_motion[idx % len(wrist_motion)] if not elevated else 15
            left = [(0.0, 0.0, 0.0)] * 17
            right = left.copy()
            for pose, x, sign in ((left, 40, 1), (right, 120, -1)):
                pose[5] = (x, 30, 1)
                pose[6] = (x - 10 * sign, 30, 1)
                pose[7] = (x + 19 * sign, 52, 1)
                pose[9] = (x + 39 * sign, y, 1)
                pose[11] = (x, 62, 1)
                pose[12] = (x - 10 * sign, 62, 1)
            yield Observation(
                idx,
                idx / 10,
                [
                    Detection((10, 10, 60, 110), 0, "person", 0.9, 1, left),
                    Detection((100, 10, 150, 110), 0, "person", 0.9, 2, right),
                ],
            )

    found, _ = detect_activity("handshake", observations([0, 4, 8, 4]), Rules())
    assert any(not item.uncertain for item in found)
    for samples in (observations([0]), observations([0, 4, 8], elevated=True)):
        candidates, _ = detect_activity("handshake", samples, Rules())
        assert all(item.uncertain for item in candidates)


def test_benchmark_endpoints(client, tmp_path):
    source = tmp_path / "bench.mp4"
    make_video(source)
    video_id = client.post("/api/videos/upload", files={"file": ("bench.mp4", source.read_bytes())}).json()[
        "id"
    ]
    response = client.post(
        "/api/benchmark",
        json={
            "modes": ["cv"],
            "profile_backends": False,
            "cases": [
                {"request": {"video_id": video_id, "query": "Is anyone visible?"}, "expected": "detected"}
            ],
        },
    )
    assert response.status_code == 202
    job = wait_job(client, response.json()["id"])
    assert job["status"] == "complete", job
    report = client.get(f"/api/benchmark/{response.json()['benchmark_id']}").json()
    assert report["result"]["summary"]["cv"]["accuracy"] == 1


def test_vlm_requires_valid_source_frame_references(tmp_path):
    from visionquery.providers import Finding
    from visionquery.query import QueryEngine
    from visionquery.schemas import Event
    from visionquery.storage import Database

    source = tmp_path / "vlm.mp4"
    make_video(source)
    engine = QueryEngine(Processor(Settings(data_dir=tmp_path), Database(tmp_path / "test.sqlite3")))
    window = Event(activity="handshake", start_time=0, end_time=1.1, explanation="Review interval.")

    class StubProvider:
        def __init__(self, indexes):
            self.indexes = indexes

        def complete(self, prompt, schema, images):
            assert schema is Finding and images and "Frame timestamps" in prompt
            return Finding(
                status="detected", frame_indexes=self.indexes, explanation="Hands appear in contact."
            )

    result, complete = engine.verify(source, "Handshake?", [window], StubProvider([0, 1]), [], pure=True)
    assert complete and result[0].evidence_timestamps[0] == 0
    assert len(result[0].evidence_timestamps) == 2
    result, complete = engine.verify(source, "Handshake?", [window], StubProvider([0, 999]), [], pure=True)
    assert complete and result[0].evidence_timestamps == [0]
    result, complete = engine.verify(source, "Handshake?", [window], StubProvider([999]), [], pure=True)
    assert not complete and not result


def test_gemini_consent_retry_and_cache(monkeypatch, tmp_path):
    import httpx

    from visionquery import providers
    from visionquery.providers import Finding, Provider, ProviderError
    from visionquery.storage import Database

    monkeypatch.setenv("GEMINI_API_KEY", "fixture-key")
    db = Database(tmp_path / "provider.sqlite3")
    disabled = Provider("gemini", Settings(gemini_model="test-model"), db, vision=True)
    with pytest.raises(ProviderError, match="allow_cloud_video"):
        disabled.complete("Classify this image", Finding, (b"jpeg",))
    assert disabled.metrics()["calls"] == 0

    calls = []

    class FixtureClient:
        def __init__(self, **kwargs):
            assert kwargs["timeout"] > 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def post(self, url, *, json, headers):
            calls.append(url)
            assert headers["x-goog-api-key"] == "fixture-key"
            assert json["contents"][0]["parts"][1]["inlineData"]["mimeType"] == "image/jpeg"
            request = httpx.Request("POST", url)
            if len(calls) == 1:
                return httpx.Response(429, request=request, headers={"Retry-After": "1"})
            return httpx.Response(
                200,
                request=request,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": Finding(
                                            status="detected",
                                            frame_indexes=[0],
                                            explanation="A person is visible.",
                                        ).model_dump_json()
                                    }
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 12},
                },
            )

    monkeypatch.setattr(providers.httpx, "Client", FixtureClient)
    monkeypatch.setattr(providers, "sleep", lambda _: None)
    enabled = Provider("gemini", Settings(allow_cloud_video=True, gemini_model="test-model"), db, vision=True)
    result = enabled.complete("Classify this image", Finding, (b"jpeg",))
    assert result.status == "detected"
    assert enabled.complete("Classify this image", Finding, (b"jpeg",)) == result
    assert enabled.metrics() == {
        "calls": 2,
        "cache_hits": 1,
        "input_tokens": 20,
        "output_tokens": 12,
        "estimated_cost_usd": None,
        "model": "test-model",
        "provider": "gemini",
    }


@pytest.mark.parametrize(
    ("question", "category", "activity"),
    [
        ("Are two people shaking hands?", "person_interaction", "handshake"),
        ("Is there a person visible in the clip?", "object_presence", None),
    ],
)
def test_explicit_query_survives_inconsistent_llm_plan(question, category, activity):
    from visionquery.planner import plan_query
    from visionquery.schemas import QueryPlan, QueryRequest

    class IncorrectPlanner:
        def complete(self, prompt, schema):
            return QueryPlan(query_type="object_interaction", activity="object_exchange", count_events=True)

    plan, trace = plan_query(QueryRequest(video_id="test", query=question), IncorrectPlanner())
    assert plan.query_type == category and plan.activity == activity
    assert not plan.count_events
    assert "fallback" in trace


def test_color_qualified_object_query_keeps_color():
    from visionquery.planner import deterministic, plan_query
    from visionquery.schemas import QueryPlan, QueryRequest

    class GenericObjectPlanner:
        def complete(self, prompt, schema):
            return QueryPlan(query_type="object_presence", required_objects=["car"])

    plan, _ = plan_query(
        QueryRequest(video_id="test", query="Is there any red car let me know?"), GenericObjectPlanner()
    )
    assert plan.query_type == "attribute_search" and plan.required_objects == ["car"]
    count = deterministic("Is there any red colour car? If yes then how many?")
    assert count.query_type == "attribute_search" and count.count_events
