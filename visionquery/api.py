import json
import logging
import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated
from uuid import uuid4

import av
import cv2
import psutil
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from .benchmark import BenchmarkRequest, evaluate
from .config import ProcessOptions, Settings
from .jobs import JobCancelled, JobQueue, QueueFull
from .processing import MissingVideo, Processor
from .query import QueryEngine
from .schemas import Answer, QueryRequest
from .storage import Database
from .video import annotate, encode_clip, frames
from .vision import center, devices

logger = logging.getLogger(__name__)


def public_video(row):
    return {key: value for key, value in row.items() if key != "path"}


def create_app(settings=None, processor_factory=Processor, engine_factory=QueryEngine):
    @asynccontextmanager
    async def lifespan(app):
        cfg = settings or Settings.load(Path(os.getenv("VISIONQUERY_CONFIG", "configs/default.yaml")))
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        db = Database(cfg.data_dir / "visionquery.sqlite3")
        jobs = JobQueue(cfg.workers, cfg.queue_size)
        app.state.processor = processor_factory(cfg, db)
        app.state.engine = engine_factory(app.state.processor)
        app.state.db = db
        app.state.jobs = jobs
        app.state.query_slots = BoundedSemaphore(cfg.workers)
        psutil.cpu_percent()
        try:
            yield
        finally:
            jobs.close()

    app = FastAPI(
        title="VisionQuery",
        version="0.1.0",
        lifespan=lifespan,
        description="CPU-first video indexing and timestamped visual evidence.",
    )

    @app.middleware("http")
    async def upload_size(request: Request, call_next):
        if request.method == "POST" and request.url.path == "/api/videos/upload":
            content_length = request.headers.get("content-length", "")
            limit = app.state.processor.settings.max_upload_mb * 1024 * 1024
            if content_length.isdigit() and int(content_length) > limit + 65536:
                return JSONResponse(
                    {"error": {"status": 413, "message": "Upload exceeds the size limit"}}, status_code=413
                )
        return await call_next(request)

    @app.exception_handler(HTTPException)
    async def http_error(_, error):
        return JSONResponse(
            {"error": {"status": error.status_code, "message": error.detail}},
            status_code=error.status_code,
            headers=error.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_, error):
        return JSONResponse(
            {
                "error": {
                    "status": 422,
                    "message": "Invalid request",
                    "fields": [{"location": item["loc"], "message": item["msg"]} for item in error.errors()],
                }
            },
            status_code=422,
        )

    @app.exception_handler(MissingVideo)
    async def missing_video(_, error):
        return JSONResponse({"error": {"status": 404, "message": "Video not found"}}, status_code=404)

    @app.exception_handler(QueueFull)
    async def busy(_, error):
        return JSONResponse(
            {"error": {"status": 429, "message": "The work queue is full"}},
            status_code=429,
            headers={"Retry-After": "2"},
        )

    @app.exception_handler(Exception)
    async def internal_error(_, error):
        logger.exception("Unhandled API error", exc_info=error)
        return JSONResponse(
            {"error": {"status": 500, "message": "Internal processing error"}}, status_code=500
        )

    @app.get("/api/health")
    def health():
        ram = psutil.virtual_memory()
        cfg = app.state.processor.settings
        return dict(
            status="ok",
            cpu_percent=psutil.cpu_percent(),
            ram_percent=ram.percent,
            process_rss_bytes=psutil.Process().memory_info().rss,
            openvino_devices=devices(),
            cloud_enabled=bool(cfg.allow_cloud_video and cfg.gemini_model and os.getenv("GEMINI_API_KEY")),
        )

    @app.post("/api/videos/upload", status_code=201)
    def upload(file: Annotated[UploadFile, File()]):
        try:
            return public_video(app.state.processor.ingest(file.file, file.filename or "video"))
        except (av.FFmpegError, ValueError, OverflowError) as error:
            raise HTTPException(422, f"Invalid video. {error}") from error
        finally:
            file.file.close()

    @app.get("/api/videos")
    def videos(offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=200)):
        return [
            public_video(row)
            for row in app.state.db.all(
                "SELECT * FROM videos ORDER BY created_at DESC,id LIMIT ? OFFSET ?", (limit, offset)
            )
        ]

    @app.get("/api/videos/{video_id}")
    def video(video_id: str):
        return public_video(app.state.processor.video(video_id))

    @app.get("/api/videos/{video_id}/media")
    def media(video_id: str):
        row = app.state.processor.video(video_id)
        return FileResponse(row["path"])

    @app.get("/api/videos/{video_id}/preview")
    def preview(video_id: str):
        processor = app.state.processor
        with processor.video_lock(video_id):
            row = processor.video(video_id)
            folder = processor.settings.data_dir / "previews"
            folder.mkdir(exist_ok=True)
            target = folder / f"{video_id}.mp4"
            if not target.is_file():
                temp = folder / f"{video_id}.tmp.mp4"
                try:
                    if not encode_clip(Path(row["path"]), temp, 0, min(row["duration"], 30)):
                        raise HTTPException(422, "No decodable frames were available for the preview")
                    temp.replace(target)
                except av.FFmpegError as error:
                    raise HTTPException(422, "The video preview could not be encoded") from error
                finally:
                    temp.unlink(missing_ok=True)
        return FileResponse(target, media_type="video/mp4")

    @app.delete("/api/videos/{video_id}")
    def delete_video(video_id: str):
        processor, db = app.state.processor, app.state.db
        with processor.video_lock(video_id):
            row = processor.video(video_id)
            queries = db.all("SELECT id FROM queries WHERE video_id=?", (video_id,))
            runs = db.all("SELECT id FROM runs WHERE video_id=?", (video_id,))
            db.execute("DELETE FROM videos WHERE id=?", (video_id,))
            root = processor.settings.data_dir
            Path(row["path"]).unlink(missing_ok=True)
            (root / "previews" / f"{video_id}.mp4").unlink(missing_ok=True)
            for item in queries:
                shutil.rmtree(root / "evidence" / item["id"], ignore_errors=True)
            for item in runs:
                (root / f"{item['id']}.faiss").unlink(missing_ok=True)
        return {"deleted": video_id}

    @app.post("/api/videos/{video_id}/process", status_code=202)
    def process(video_id: str, options: ProcessOptions | None = None):
        processor = app.state.processor
        processor.video(video_id)

        def work(progress, cancel):
            run = processor.process(
                video_id, options or processor.settings.processing, progress=progress, cancel=cancel
            )
            return dict(run_id=run["id"], cached=run["cached"], metrics=json.loads(run["metrics"]))

        return app.state.jobs.submit("process", work)

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        row = app.state.jobs.get(job_id)
        if row is None:
            raise HTTPException(404, "Job not found")
        return row

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        row = app.state.jobs.get(job_id, cancel=True)
        if row is None:
            raise HTTPException(404, "Job not found")
        return row

    @app.post("/api/query", response_model=Answer)
    def query(request: QueryRequest):
        if not app.state.query_slots.acquire(blocking=False):
            raise QueueFull
        try:
            return app.state.engine.answer(request)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        finally:
            app.state.query_slots.release()

    @app.get("/api/query/{query_id}", response_model=Answer)
    def query_result(query_id: str):
        row = app.state.db.one("SELECT answer FROM query_results WHERE query_id=?", (query_id,))
        if not row:
            raise HTTPException(404, "Query not found")
        return Answer.model_validate_json(row["answer"])

    @app.get("/api/evidence/{query_id}/{name}")
    def evidence(query_id: str, name: str):
        row = app.state.db.one("SELECT answer FROM query_results WHERE query_id=?", (query_id,))
        url = f"/api/evidence/{query_id}/{name}"
        answer = Answer.model_validate_json(row["answer"]) if row else None
        if not answer or not any(
            url == item.evidence_clip or url in item.evidence_frames for item in answer.events
        ):
            raise HTTPException(404, "Evidence not found")
        path = app.state.processor.settings.data_dir / "evidence" / query_id / name
        if not path.is_file():
            raise HTTPException(404, "Evidence not found")
        return FileResponse(path)

    @app.get("/api/videos/{video_id}/tracks")
    def tracks(video_id: str, run_id: str | None = None, history: bool = False):
        app.state.processor.video(video_id)
        if run_id:
            run = app.state.db.one(
                """SELECT id FROM runs WHERE video_id=? AND id=? AND status='complete'
                                    AND profile!='semantic'""",
                (video_id, run_id),
            )
        else:
            run = app.state.db.one(
                """SELECT id FROM runs WHERE video_id=? AND status='complete'
                                    AND profile!='semantic' ORDER BY rowid DESC LIMIT 1""",
                (video_id,),
            )
        return dict(
            run_id=run["id"] if run else None,
            tracks=app.state.db.tracks(run["id"], history=history) if run else [],
        )

    @app.get("/api/videos/{video_id}/frame")
    def frame(video_id: str, time: float = Query(0, ge=0), run_id: str | None = None):
        processor, db = app.state.processor, app.state.db
        with processor.video_lock(video_id):
            row = processor.video(video_id)
            run = tracks(video_id, run_id)["run_id"]
            if run is None:
                raise HTTPException(404, "Process the video in a tracking or pose profile first")
            nearby = list(db.observations(run, max(0, time - 0.6), time + 0.6))
            if not nearby:
                raise HTTPException(404, "No processed observation near this time")
            observation = min(nearby, key=lambda item: abs(time - item.time))
            t = observation.time
            image = next(frames(Path(row["path"]), start=max(0, t - 1e-7), end=t + 1e-5), None)
            if image is None:
                raise HTTPException(404, "The evidence frame could not be decoded")
            trails = {}
            for previous in db.observations(run, max(0, t - 1.5), t):
                for item in previous.detections:
                    if item.track_id is not None:
                        trails.setdefault(item.track_id, []).append(center(item.box))
            ok, encoded = cv2.imencode(".jpg", annotate(image.image, observation, trails))
            if not ok:
                raise HTTPException(500, "The annotated frame could not be encoded")
        return Response(encoded.tobytes(), media_type="image/jpeg", headers={"X-Frame-Time": str(t)})

    def event_rows(video_id, limit):
        return app.state.db.all(
            """
            SELECT a.*, q.created_at FROM activities a JOIN queries q ON a.query_id=q.id
            WHERE q.video_id=? ORDER BY a.start_time LIMIT ?
            """,
            (video_id, limit),
        )

    @app.get("/api/videos/{video_id}/events")
    def events(video_id: str, limit: int = Query(500, ge=1, le=2000)):
        app.state.processor.video(video_id)
        return [
            dict(json.loads(item["event"]), query_id=item["query_id"]) for item in event_rows(video_id, limit)
        ]

    @app.get("/api/videos/{video_id}/timeline")
    def timeline(video_id: str, limit: int = Query(500, ge=1, le=2000)):
        row = app.state.processor.video(video_id)
        return dict(
            duration=row["duration"],
            events=events(video_id, limit),
            runs=app.state.db.all(
                """SELECT id, profile, metrics, created_at FROM runs
                                           WHERE video_id=? AND status='complete' ORDER BY rowid DESC LIMIT 100""",
                (video_id,),
            ),
        )

    @app.post("/api/benchmark", status_code=202)
    def benchmark(spec: BenchmarkRequest):
        for case in spec.cases:
            app.state.processor.video(case.request.video_id)
        benchmark_id = uuid4().hex
        db = app.state.db
        db.execute("INSERT INTO benchmarks(id,status) VALUES (?,'queued')", (benchmark_id,))

        def work(progress, cancel):
            db.execute("UPDATE benchmarks SET status='running' WHERE id=?", (benchmark_id,))
            try:
                result = evaluate(app.state.engine, spec, progress, cancel)
            except JobCancelled:
                raise
            except Exception as error:
                db.execute(
                    "UPDATE benchmarks SET status='failed',result=? WHERE id=?",
                    (json.dumps({"error": str(error)}), benchmark_id),
                )
                raise
            db.execute(
                "UPDATE benchmarks SET status='complete',result=? WHERE id=?",
                (json.dumps(result), benchmark_id),
            )
            return {"benchmark_id": benchmark_id}

        try:
            row = app.state.jobs.submit(
                "benchmark",
                work,
                on_cancel=lambda: db.execute(
                    "UPDATE benchmarks SET status='cancelled' WHERE id=?", (benchmark_id,)
                ),
            )
        except QueueFull:
            db.execute("DELETE FROM benchmarks WHERE id=?", (benchmark_id,))
            raise
        return dict(row, benchmark_id=benchmark_id)

    @app.get("/api/benchmark/{benchmark_id}")
    def benchmark_result(benchmark_id: str):
        row = app.state.db.one("SELECT * FROM benchmarks WHERE id=?", (benchmark_id,))
        if row is None:
            raise HTTPException(404, "Benchmark not found")
        return dict(row, result=json.loads(row["result"]) if row["result"] else None)

    return app


app = create_app()
