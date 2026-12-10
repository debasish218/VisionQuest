# Architecture and operations

```mermaid
flowchart LR
    A[Upload and hash] --> B[FFmpeg presentation timestamps]
    B --> C[YOLO11 and ByteTrack]
    B --> D[CLIP frame and segment embeddings]
    C --> E[(SQLite observations)]
    D --> F[(FAISS vectors)]
    Q[Validated query plan] --> E
    Q --> F
    E --> G[Temporal rules]
    F --> H[Ranked candidates]
    G --> I[Optional VLM review]
    H --> I
    B -->|VLM-only sampled windows| I
    G --> J[Structured answer and evidence]
    I --> J
```

- `video.py` incrementally decodes via PyAV's FFmpeg bindings and uses OpenCV for image conversion, resizing, and overlays. Timestamps are relative to the video stream origin and come from presentation timestamps, including variable-frame-rate input. Sampling advances on the timestamp grid. Clips preserve frame spacing and omit audio.
- `processing.py` provides low-rate semantic indexing and higher-rate tracking and pose profiles. Ambiguous handshake windows can be reprocessed at higher cadence. Full-video and interval runs are independently cached. The processing fingerprint includes model artifact modification times, explicit model revision, config, and interval. Update `model_revision` when changing the content of remote or externally managed model tags.
- `vision.py` loads YOLO models lazily, keeps one tracker per class, and associates jointly visible pose with track boxes and recent matches. In a person-only pose run the pose detector can supply the boxes used by ByteTrack. The sampled frame rate and missing timestamp slots control the approximately time-based ByteTrack buffer. Track IDs from dense windows use their own `run_id`; IDs can coincide across runs.
- `activities.py` exposes a stream-based activity detector interface. Handshake checks sustained wrist contact, reachable inward arm geometry, relative approach, and synchronized vertical movement. High wrist position, body overlap, and nearby objects make the interaction ambiguous. Its heuristic score is the fraction of displayed rule criteria satisfied in the latest supporting window. Occlusion, camera panning, a brief or static handshake, perspective, and loose clothing can reduce reliability. Replacing a detector with a trained temporal classifier can reuse `Observation` and `Event`.
- `exports.py` runs static YOLO11 exports through ONNX Runtime and OpenVINO using a configurable CPU thread limit.
- `semantic.py` stores L2-normalized CLIP frame vectors and short pooled segment vectors in one flat FAISS index per run. SQLite maps each vector to a timestamped segment. Search applies time filtering and near-time deduplication before returning top-K candidates.
- `planner.py` validates structured Ollama responses and normalizes them to the supported capabilities. The deterministic parser covers common wording. Question text and model outputs are data. The implementation dispatches to fixed Python operations.
- `providers.py` uses a labeled contact sheet for Ollama and ordered downscaled JPEG frames for Gemini. Evidence timestamps are resolved from frame references and video metadata. Providers return constrained verdicts and explanations. The application builds the overall answer and keeps model explanations attached to their evidence windows. A VLM can still misinterpret images.
- `storage.py` uses foreign keys, schema versioning, WAL, and transaction-scoped writes. Cache reads only observe complete runs. On startup, partial runs are discarded. Video files and clips are stored on disk. Deleting a video removes its indexed runs, query results, and evidence. Provider response entries are content-keyed and can be removed separately by clearing `provider_cache`.
- `jobs.py` limits queued work and supports cooperative cancellation at decode and batch boundaries. Jobs and their progress live in memory. Processing results and completed benchmarks persist. SQLite is shared by threads within one API process.

Use a trusted localhost or private network deployment. The included API has no authentication or user tenancy. A public deployment requires authentication, authorization, transport security, and appropriate upload and storage controls. In particular, source videos and evidence use the same API access boundary.

## REST paths

| Method | Route |
| --- | --- |
| GET | `/api/health` |
| POST | `/api/videos/upload` |
| GET | `/api/videos`, `/api/videos/{video_id}`, `/api/videos/{video_id}/media`, `/api/videos/{video_id}/preview`, `/api/videos/{video_id}/frame` |
| DELETE | `/api/videos/{video_id}` |
| POST | `/api/videos/{video_id}/process` |
| GET | `/api/jobs/{job_id}` |
| POST | `/api/jobs/{job_id}/cancel` |
| POST | `/api/query` |
| GET | `/api/query/{query_id}`, `/api/evidence/{query_id}/{name}` |
| GET | `/api/videos/{video_id}/tracks`, `/api/videos/{video_id}/events`, `/api/videos/{video_id}/timeline` |
| POST | `/api/benchmark` |
| GET | `/api/benchmark/{benchmark_id}` |

POST processing and benchmark requests return a job ID. Poll the job endpoint or request cancellation. Queries return a structured answer synchronously and may take time on the first request. API clients can omit a processing override to use the server configuration. `GET /api/videos/{video_id}/tracks?run_id=…&history=true` includes boxes, centroids, timestamp and confidence histories, and available pose trajectories. For long videos, the default track endpoint returns summaries.

```sh
curl -F 'file=@clip.mp4' http://127.0.0.1:8000/api/videos/upload
curl -H 'Content-Type: application/json' \
  -d '{"video_id":"<id from upload>","query":"When did two people shake hands?","mode":"cv"}' \
  http://127.0.0.1:8000/api/query
```
