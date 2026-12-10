"""Prepare the licensed benchmark clips and evaluate all selected modes and backends."""

import argparse
import hashlib
import json
import os
import platform
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
import httpx

from visionquery.benchmark import BenchmarkRequest, evaluate
from visionquery.config import Settings
from visionquery.processing import Processor
from visionquery.query import QueryEngine
from visionquery.storage import Database
from visionquery.video import encode_clip


def prepare(manifest, root):
    root.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, source in manifest["sources"].items():
        media = root / f"{name}.webm"
        if not media.exists():
            response = httpx.get(
                source["url"],
                follow_redirects=True,
                timeout=60,
                headers={
                    "User-Agent": "VisionQueryResearch/0.1 reproducible evaluation",
                },
            )
            response.raise_for_status()
            media.write_bytes(response.content)
        if hashlib.sha256(media.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Source checksum mismatch for {name}")
    for case in manifest["cases"]:
        media = root / f"{case['source']}.webm"
        path = root / f"{case['id']}.mp4"

        def transform(frame):
            if "mask" not in case:
                return frame
            h, w = frame.image.shape[:2]
            left, top, right, bottom = case["mask"]
            image = frame.image.copy()
            cv2.rectangle(
                image, (round(left * w), round(top * h)), (round(right * w), round(bottom * h)), (0, 0, 0), -1
            )
            return replace(frame, image=image)

        if not encode_clip(media, path, *case["trim"], transform=transform):
            raise ValueError(f"No decoded frames for {case['id']}")
        paths[case["id"]] = path
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/dataset.json"))
    parser.add_argument("--media-dir", type=Path, default=Path("data/benchmark_media"))
    parser.add_argument("--output", type=Path, default=Path("reports/benchmark.json"))
    parser.add_argument("--provider", choices=("none", "ollama", "gemini"), default="none")
    parser.add_argument(
        "--modes", nargs="+", choices=("cv", "vlm", "hybrid"), default=["cv", "vlm", "hybrid"]
    )
    parser.add_argument("--backends", nargs="+", choices=("torch", "onnx", "openvino"), default=["torch"])
    parser.add_argument("--devices", nargs="+", choices=("CPU", "GPU"), default=["CPU"])
    parser.add_argument("--no-backend-profiles", action="store_true")
    parser.add_argument("--ollama-pid", type=int, help="Include local Ollama server and runner resources")
    args = parser.parse_args()
    cfg = Settings.load(args.config)
    if args.provider == "gemini" and not cfg.allow_cloud_video:
        parser.error("Gemini requires allow_cloud_video in the configuration.")
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(cfg.data_dir / "visionquery.sqlite3")
    processor = Processor(cfg, db)
    manifest = json.loads(args.dataset.read_text())
    paths = prepare(manifest, args.media_dir)
    cases = []
    for item in manifest["cases"]:
        path = paths[item["id"]]
        with path.open("rb") as handle:
            video = processor.ingest(handle, path.name)
        scale = [video["width"], video["height"]] * 2
        tracks = [
            {**track, "box": [v * n for v, n in zip(track["box"], scale)]} for track in item.get("tracks", [])
        ]
        cases.append(
            dict(
                case_id=item["id"],
                expected=item["expected"],
                intervals=item.get("intervals", []),
                tracks=tracks,
                request=dict(
                    video_id=video["id"], query="Are two people shaking hands?", provider=args.provider
                ),
            )
        )
    spec = BenchmarkRequest(
        cases=cases,
        modes=args.modes,
        backends=args.backends,
        devices=args.devices,
        profile_backends=not args.no_backend_profiles,
    )
    result = evaluate(
        QueryEngine(processor),
        spec,
        lambda value, status: print(f"{value:6.1%} {status}", flush=True),
        server_pid=args.ollama_pid,
    )
    packages = {}
    for name in ("av", "torch", "ultralytics", "transformers", "faiss-cpu", "onnxruntime", "openvino"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    result["environment"] = dict(
        python=platform.python_version(),
        platform=platform.system(),
        cpu=platform.processor(),
        logical_cpu_count=os.cpu_count(),
        packages=packages,
        processing=cfg.processing.model_dump(),
        provider=args.provider,
        cpu_threads=cfg.cpu_threads,
        vlm_frames=cfg.vlm_frames,
        vlm_windows=cfg.vlm_windows,
        ollama_text=cfg.ollama_text,
        ollama_vision=cfg.ollama_vision,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
