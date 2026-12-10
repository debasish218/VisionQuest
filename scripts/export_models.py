"""Export static batch-one YOLO11 models for CPU/GPU comparison."""

import argparse
import os
import shutil
from pathlib import Path

from visionquery.config import Settings

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
parser.add_argument("--backend", choices=("onnx", "openvino"), required=True)
parser.add_argument("--resolution", type=int, default=640)
parser.add_argument("--int8-data", help="Representative calibration dataset YAML for OpenVINO")
args = parser.parse_args()
if args.int8_data and args.backend != "openvino":
    parser.error("--int8-data requires OpenVINO")
if args.resolution < 160 or args.resolution > 1280 or args.resolution % 32:
    parser.error("Resolution must be a multiple of 32 from 160 through 1280.")
cfg = Settings.load(args.config)
os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg.data_dir / "ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

torch.set_num_threads(cfg.cpu_threads)
cfg.artifact_dir.mkdir(parents=True, exist_ok=True)
for weights in (cfg.detector, cfg.pose):
    stem = f"{Path(weights).stem}-{args.resolution}"
    export_options = {"int8": True, "data": args.int8_data} if args.int8_data else {}
    Path(weights).parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)
    exported = Path(
        model.export(
            format=args.backend,
            imgsz=args.resolution,
            batch=1,
            dynamic=False,
            simplify=False,
            device="cpu",
            **export_options,
        )
    )
    if args.backend == "onnx":
        target = cfg.artifact_dir / f"{stem}.onnx"
        shutil.copy2(exported, target)
    else:
        target = cfg.artifact_dir / f"{stem}_openvino_model"
        if exported.resolve() != target.resolve():
            shutil.copytree(exported, target, dirs_exist_ok=True)
    print(target)
