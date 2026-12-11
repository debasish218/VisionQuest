# VisionQuest

Search local video with natural language and open the frames or clips that support each answer. VisionQuest combines YOLO11, ByteTrack, pose rules, and CLIP retrieval. An optional vision-language model reviews selected frames.

## Run on Linux

Use Python 3.11 on an x86-64 Linux machine. The default setup uses CPU inference and needs no API key.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[vision,semantic,ui,dev]'
uvicorn visionquery.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, activate the same environment and run:

```sh
streamlit run frontend/dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the dashboard at [localhost:8501](http://localhost:8501) or the API docs at [localhost:8000/docs](http://localhost:8000/docs). Upload an MP4, AVI, MOV, or MKV. Preprocessing is optional. A query computes and caches features as needed. The dashboard creates a browser-compatible preview of the first 30 seconds. Previews and evidence clips use H.264 MP4.

```sh
docker compose up --build
```

The Compose stack exposes both services on loopback and persists its database, media, and model caches in named volumes. Use one Uvicorn process per data directory. The API is designed for a trusted local machine or private deployment.

## Ask about a video

| Question | Evidence used |
| --- | --- |
| Is there a backpack? | COCO detection and timestamped evidence |
| How many people were visible at once? | Peak per-frame person detections |
| How many unique people appeared? | Distinct ByteTrack track IDs |
| When did two people shake hands? | Wrist, elbow, shoulder, torso, track motion, and contact duration |
| How many people entered the room? | Foot-position crossings into a user-selected region |
| Was someone sitting on a chair? | Pose and chair overlap |
| When did someone fall? | Hip descent and torso rotation |
| Who is wearing a red shirt? | CLIP candidates, with optional VLM review |
| Did two people exchange an object? | CLIP candidate retrieval and VLM review |

The API accepts a normalized rectangle for region queries. `x1,y1` is the top-left corner, and `x2,y2` is the bottom-right corner. Coordinates range from 0 to 1 relative to the source video. A track must be observed crossing the boundary to count as entering or leaving.

The three modes share the same query interface.

| Mode | Execution | Coverage |
| --- | --- | --- |
| Computer vision (`cv`) | Detection, tracking, pose rules or CLIP retrieval as required | Supports COCO objects, track counts, region crossings and supported pose rules. Semantic matches are candidates. High fives, hugs, and handoffs require a VLM. |
| Vision-language model (`vlm`) | Bounded, ordered timestamped samples across the selected range | Supports visible evidence in the sampled frames. Track counts and region crossings are unsupported. |
| Hybrid (`hybrid`) | Structured CV evidence or CLIP candidates followed by optional VLM verification | ByteTrack remains the source of counts. Detailed interaction confirmation depends on candidate coverage and the selected VLM. |

A track ID identifies a track within a processing run. Re-entry, occlusion, association errors, and camera cuts can split or switch IDs. They cannot establish identity between videos. Pose activities are image-space heuristics. CLIP cosine similarity and detector confidence describe their specific model outputs. Neither is a calibrated probability of an activity. The answer reports uncertainty when the available evidence does not resolve the question.

### Dashboard example

Hybrid mode answers “Is there a red car?” using Qwen3 for query planning and Gemma 3 to review the visual evidence. The screenshots show the dashboard under its previous name, VisionQuery.

![VisionQuest dashboard showing the red-car query, Detected status, and the 9.00–9.50 second match](docs/images/hybrid-red-car-query.png)

The evidence view shows the red car parked on the left, partly hidden behind a table.

![VisionQuest evidence frame showing the red car on the left side of the street](docs/images/hybrid-red-car-evidence.png)

## Models and inference

The first use of a model downloads its published weights. For offline use, provision weights and the CLIP cache first, then set `HF_HUB_OFFLINE=1` and `YOLO_OFFLINE=true`. `configs/default.yaml` controls frame rates, input resolution, detector thresholds, ByteTrack thresholds, workers, and provider settings. Set `VISIONQUERY_CONFIG` to load another YAML file.

For local model planning and verification, use a current Ollama release and pull the models:

```sh
OLLAMA_NO_CLOUD=1 ollama serve
# In another terminal:
ollama pull qwen3:4b
ollama pull gemma3:4b
```

Select **Local Ollama** in the dashboard. The default Ollama address is `http://127.0.0.1:11434`. Inside Compose, set `ollama_url` to a reachable address such as `http://host.docker.internal:11434` and configure the host service to listen on the appropriate Docker-facing interface. Requests unload each local LLM after use to bound model residency.

Start the dashboard with `VISIONQUERY_DEFAULT_PROVIDER=ollama` to default to Hybrid mode and select local Ollama automatically for Hybrid and VLM queries. Query results show which models ran for text planning and visual review.

Gemini is optional. Set `allow_cloud_video: true`, choose a supported `gemini_model` in YAML, and export `GEMINI_API_KEY` before starting the API. Selected JPEG frames and the query text are sent to Google when the Gemini provider is selected. API availability, quotas, and pricing depend on the model and account. Optional input and output rates in YAML enable estimated cost reporting. [Gemini API](https://ai.google.dev/api/generate-content) · [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)

For OpenVINO and ONNX Runtime, install the relevant extra and export both YOLO models at the desired resolution:

```sh
python -m pip install -e '.[openvino,onnx]'
python scripts/export_models.py --backend openvino --resolution 640
python scripts/export_models.py --backend onnx --resolution 640
```

Select the corresponding backend and resolution in the dashboard. OpenVINO CPU is the default target for that backend. The GPU selection uses the device available to OpenVINO and falls back to CPU if it is unavailable or cannot initialize. The health endpoint lists visible devices. Inference through exported models uses static batch-one graphs. Optional OpenVINO INT8 export takes a representative dataset YAML through `--int8-data`.

## Evaluate and develop

```sh
pytest -q
ruff check .
ruff format --check .
python scripts/run_benchmark.py --modes cv --backends torch onnx openvino --devices CPU GPU
python scripts/run_benchmark.py --provider ollama --modes cv vlm hybrid --no-backend-profiles
```

The benchmark downloads checksum-pinned licensed source videos, produces the evaluation clips, and writes a JSON report with per-case outcomes, measured runtime and resource use, and backend profiles. See the [evaluation notes](benchmarks/README.md) and [architecture and operations guide](docs/architecture.md).

## License

VisionQuest uses the [GNU AGPL v3](LICENSE) because its default detector, pose models, and ByteTrack adapter use Ultralytics. Ultralytics also offers an Enterprise license for deployments that need different terms. An ONNX or OpenVINO export does not remove the original model's terms. [Ultralytics licensing](https://www.ultralytics.com/license)

Qwen3 4B is published under Apache 2.0. Gemma 3 4B uses the Gemma Terms of Use. CLIP has its own model card and use limitations. Benchmark video licenses are listed separately and apply to the source footage and generated derivatives. [Qwen3 4B](https://ollama.com/library/qwen3:4b) · [Gemma 3 4B](https://ollama.com/library/gemma3:4b) · [OpenAI CLIP model card](https://huggingface.co/openai/clip-vit-base-patch32) · [OpenAI CLIP source license](https://github.com/openai/CLIP/blob/main/LICENSE)

OpenVINO uses Apache 2.0. ONNX Runtime and FAISS use MIT. FFmpeg terms depend on the included codecs and build options, including the H.264 encoder used for clips. [OpenVINO license](https://github.com/openvinotoolkit/openvino/blob/master/LICENSE) · [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) · [FAISS license](https://github.com/facebookresearch/faiss/blob/main/LICENSE) · [FFmpeg licensing](https://ffmpeg.org/legal.html)
