"""Streamlit interface for a privately hosted VisionQuest backend."""

import json
import os

import httpx
import streamlit as st

API = os.getenv("VISIONQUERY_API", "http://127.0.0.1:8000").rstrip("/")
MEDIA_API = os.getenv("VISIONQUERY_MEDIA_API", API).rstrip("/")
DEFAULT_TO_LOCAL_OLLAMA = os.getenv("VISIONQUERY_DEFAULT_PROVIDER") == "ollama"
st.set_page_config(page_title="VisionQuest", page_icon="🎞️", layout="wide")


def request(method, path, **kwargs):
    try:
        response = httpx.request(method, f"{API}{path}", timeout=900, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as error:
        detail = error.response.json().get("error", {}).get("message")
        st.error(detail or f"Request failed (HTTP {error.response.status_code}).")
    except (ValueError, httpx.RequestError) as error:
        st.error(f"Could not reach the VisionQuest API. {error}")
    return None


@st.fragment(run_every=2)
def machine_status():
    data = request("GET", "/api/health")
    if data:
        st.caption(
            f"CPU {data['cpu_percent']:.0f}% · RAM {data['ram_percent']:.0f}% · "
            f"API process {data['process_rss_bytes'] / 2**20:.0f} MiB"
        )
        st.session_state["cloud_enabled"] = data["cloud_enabled"]


@st.fragment(run_every=1)
def job_status(key):
    job_id = st.session_state.get(key)
    if not job_id:
        return
    job = request("GET", f"/api/jobs/{job_id}")
    if not job:
        return
    if job["status"] in ("queued", "running"):
        st.progress(job["progress"], text=job["message"])
        if st.button("Cancel job", key=f"cancel-{key}"):
            request("POST", f"/api/jobs/{job_id}/cancel")
    elif job["status"] == "complete":
        st.success(job["message"])
    elif job["status"] == "failed":
        st.error(job["message"])
    else:
        st.info(job["message"])


def evidence(answer, video):
    status = answer["status"].replace("_", " ").capitalize()
    st.markdown(f"**{status}**")
    st.write(answer["answer"])
    roles = {"planner": "Text planning", "vision": "Visual review"}
    for role, usage in answer["usage"].items():
        if usage["input_tokens"] or usage["output_tokens"] or usage["cache_hits"]:
            st.caption(f"{roles[role]} · {usage.get('model') or usage['provider']}")
    for index, event in enumerate(answer["events"], 1):
        start, end = event["start_time"], event["end_time"]
        label = event["activity"].replace("_", " ").capitalize()
        with st.expander(f"{start:.2f}–{end:.2f} s · {label}", expanded=index == 1):
            st.write(event["explanation"])
            if event.get("heuristic_score") is not None:
                st.caption(f"Rule criteria satisfied {event['heuristic_score']:.0%}")
            if event["track_ids"]:
                st.caption("Track IDs " + ", ".join(map(str, event["track_ids"])))
            if event["evidence_clip"]:
                st.video(f"{MEDIA_API}{event['evidence_clip']}")
            else:
                st.video(f"{MEDIA_API}/api/videos/{video['id']}/media", start_time=int(start))
            images = [f"{MEDIA_API}{url}" for url in event["evidence_frames"]]
            if images:
                st.image(images)
            if event.get("visual_observations"):
                st.json(event["visual_observations"], expanded=False)
            if event["supporting_features"]:
                st.json(event["supporting_features"], expanded=False)
    with st.expander("Execution trace"):
        st.json(answer["execution_trace"])
        if answer["usage"]:
            st.json(answer["usage"])


st.title("VisionQuest")
with st.sidebar:
    machine_status()
    uploaded = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
    if uploaded and st.button("Upload", type="primary"):
        uploaded.seek(0)
        result = request(
            "POST",
            "/api/videos/upload",
            files={"file": (uploaded.name, uploaded, uploaded.type or "application/octet-stream")},
        )
        if result:
            st.session_state["selected_video"] = result["id"]
            st.toast("Existing video selected" if result["duplicate"] else "Video uploaded")
    videos = request("GET", "/api/videos") or []
    video_map = {item["id"]: item for item in videos}
    ids = list(video_map)
    if st.session_state.get("selected_video") not in ids and ids:
        st.session_state["selected_video"] = ids[0]
    video_id = st.selectbox(
        "Video library",
        ids,
        format_func=lambda item: video_map[item]["name"],
        key="selected_video",
        index=0 if ids else None,
    )
    with st.expander("Processing options"):
        profile = st.selectbox("Preprocessing features", ["tracks", "pose", "semantic"])
        backend = st.selectbox("Inference backend", ["torch", "openvino", "onnx"])
        device = st.selectbox("OpenVINO device", ["CPU", "GPU", "AUTO"], disabled=backend != "openvino")
        resolution = st.selectbox("Model input size", [320, 480, 640, 960], index=2)
        tracking_fps = st.slider("Tracking frames per second", 2, 30, 8)
        semantic_fps = st.slider("Semantic frames per second", 0.25, 5.0, 1.0, 0.25)
        thresholds = st.columns(2)
        confidence = thresholds[0].slider("Detection confidence", 0.05, 0.95, 0.1, 0.05)
        iou = thresholds[1].slider("Detection IoU", 0.05, 0.95, 0.7, 0.05)
        options = dict(
            profile=profile,
            backend=backend,
            device=device,
            resolution=resolution,
            tracking_fps=tracking_fps,
            semantic_fps=semantic_fps,
            confidence=confidence,
            iou=iou,
        )
        if st.button("Process video", disabled=not video_id):
            result = request("POST", f"/api/videos/{video_id}/process", json=options)
            if result:
                st.session_state["process_job"] = result["id"]
        job_status("process_job")

search, timeline, benchmarks = st.tabs(["Search", "Timeline and tracks", "Benchmarks"])
with search:
    if not video_id:
        st.info("Upload a video to begin.")
    else:
        video = video_map[video_id]
        source_url = f"{MEDIA_API}/api/videos/{video_id}/preview"
        with st.expander("Video preview"):
            st.video(source_url)
            st.caption(
                f"{video['width']} × {video['height']} · {video['duration']:.2f} s total · "
                f"{min(30, video['duration']):.2f} s preview"
            )
        with st.form("query"):
            question = st.text_input(
                "Ask a question about the video", placeholder="When do two people shake hands?"
            )
            a, b = st.columns(2)
            names = {"cv": "Computer vision", "vlm": "Vision-language model", "hybrid": "Hybrid"}
            modes = list(names)
            default_mode = "hybrid" if DEFAULT_TO_LOCAL_OLLAMA else "cv"
            mode = a.selectbox(
                "Execution mode", modes, index=modes.index(default_mode), format_func=names.get
            )
            choices = ["none", "ollama"] + (["gemini"] if st.session_state.get("cloud_enabled") else [])
            if DEFAULT_TO_LOCAL_OLLAMA:
                choices.insert(0, "auto")
            provider = b.selectbox(
                "Model provider",
                choices,
                format_func={
                    "auto": "Automatic (local Ollama for Hybrid and VLM)",
                    "none": "None",
                    "ollama": "Local Ollama",
                    "gemini": "Cloud Gemini",
                }.get,
            )
            with st.expander("Time range and region"):
                t0, t1 = st.columns(2)
                start = t0.number_input("Start (seconds)", min_value=0.0, value=0.0)
                end = t1.number_input("End (0 means full duration)", min_value=0.0, value=0.0)
                has_region = st.checkbox("Use a normalized region")
                cols = st.columns(4)
                region = {
                    key: col.number_input(key, 0.0, 1.0, value, 0.05)
                    for col, key, value in zip(cols, ("x1", "y1", "x2", "y2"), (0.2, 0.2, 0.8, 0.8))
                }
            submit = st.form_submit_button("Search video", type="primary")
        if submit and question.strip():
            selected_provider = provider
            if provider == "auto":
                selected_provider = "none" if mode == "cv" else "ollama"
            with st.spinner("Analyzing the requested evidence…"):
                answer = request(
                    "POST",
                    "/api/query",
                    json=dict(
                        video_id=video_id,
                        query=question,
                        mode=mode,
                        provider=selected_provider,
                        processing=options,
                        start_time=start,
                        end_time=end or None,
                        region=region if has_region else None,
                    ),
                )
                if answer:
                    st.session_state["last_answer"] = video_id, answer
        last = st.session_state.get("last_answer")
        if last and last[0] == video_id:
            evidence(last[1], video)
with timeline:
    if video_id and st.button("Load timeline and tracks"):
        st.session_state["timeline"] = (
            video_id,
            request("GET", f"/api/videos/{video_id}/timeline"),
            request("GET", f"/api/videos/{video_id}/tracks"),
        )
    loaded = st.session_state.get("timeline")
    if loaded and loaded[0] == video_id:
        if loaded[1]:
            events = loaded[1]["events"]
            if events:
                st.vega_lite_chart(
                    {
                        "data": {
                            "values": [dict(event, row=index + 1) for index, event in enumerate(events)]
                        },
                        "mark": {"type": "bar", "size": 9},
                        "encoding": {
                            "y": {"field": "row", "type": "ordinal", "axis": None},
                            "x": {
                                "field": "start_time",
                                "type": "quantitative",
                                "title": "Video time (seconds)",
                            },
                            "x2": {"field": "end_time"},
                            "color": {"field": "activity", "type": "nominal", "title": "Activity"},
                            "tooltip": [
                                {"field": field}
                                for field in ("activity", "start_time", "end_time", "uncertain")
                            ],
                        },
                    }
                )
                selection = st.selectbox(
                    "Jump to event",
                    range(len(events)),
                    format_func=lambda idx: f"{events[idx]['start_time']:.2f} s · {events[idx]['activity']}",
                )
                event = events[selection]
                if event["evidence_clip"]:
                    st.video(f"{MEDIA_API}{event['evidence_clip']}")
            else:
                st.info("Run a query to populate the activity timeline.")
        if loaded[2]:
            st.dataframe(loaded[2]["tracks"])
        runs = [row for row in (loaded[1] or {}).get("runs", []) if row["profile"] in {"tracks", "pose"}]
        if runs:
            st.subheader("Track and pose preview")
            run_map = {row["id"]: row for row in runs}
            run_id = st.selectbox(
                "Processing run",
                list(run_map),
                format_func=lambda key: (
                    f"{run_map[key]['profile'].capitalize()} · {run_map[key]['created_at']}"
                ),
            )
            metrics = json.loads(run_map[run_id]["metrics"])
            start, end = metrics["start_time"], metrics["end_time"]
            preview_time = st.slider(
                "Frame time (seconds)",
                float(start),
                float(end),
                float(start),
                min(0.1, end - start),
                key=f"preview-{run_id}",
            )
            path = f"/api/videos/{video_id}/frame?time={preview_time}&run_id={run_id}"
            try:
                frame = httpx.get(f"{API}{path}", timeout=15)
                if frame.is_success:
                    st.image(
                        frame.content, caption=f"Frame at {float(frame.headers['X-Frame-Time']):.2f} seconds"
                    )
                else:
                    st.info("No processed frame is available at this position.")
            except httpx.RequestError:
                st.error("Could not load the annotated frame.")
with benchmarks:
    with st.form("benchmark"):
        spec = st.text_area(
            "Benchmark specification (JSON)", help="Use the BenchmarkRequest schema at /docs."
        )
        submitted = st.form_submit_button("Run benchmark")
    if submitted and spec:
        try:
            job = request("POST", "/api/benchmark", json=json.loads(spec))
            if job:
                st.session_state["benchmark_job"] = job["id"]
                st.session_state["benchmark_id"] = job["benchmark_id"]
        except ValueError:
            st.error("Enter valid JSON.")
    job_status("benchmark_job")
    benchmark_id = st.text_input("Benchmark ID", value=st.session_state.get("benchmark_id", ""))
    if benchmark_id and st.button("Load report"):
        report = request("GET", f"/api/benchmark/{benchmark_id}")
        if report:
            st.write(report["status"])
            if report["status"] == "complete":
                body = report["result"]
                summaries = [dict(mode=mode, **row) for mode, row in body["summary"].items()]
                left, right = st.columns(2)
                left.bar_chart(
                    summaries, x="mode", y="accuracy", x_label="Execution mode", y_label="Accuracy"
                )
                right.bar_chart(
                    summaries,
                    x="mode",
                    y="mean_end_to_end_seconds",
                    x_label="Execution mode",
                    y_label="Mean end-to-end time (s)",
                )
                st.dataframe(summaries)
                st.dataframe(body["backend_profiles"])
                st.dataframe(body["cases"])
                st.download_button(
                    "Download report", data=json.dumps(body, indent=2), file_name="visionquery-benchmark.json"
                )
