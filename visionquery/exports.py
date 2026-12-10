"""Explicit CPU thread limits for static, raw YOLO11 exports."""

import ast
from pathlib import Path

import cv2
import numpy as np
import yaml

from .config import ProcessOptions, Settings
from .schemas import Detection


class ExportedYolo:
    def __init__(self, weights: str, options: ProcessOptions, settings: Settings, pose: bool):
        import torch
        from ultralytics.data.augment import LetterBox
        from ultralytics.nn.autobackend import check_class_names

        self.torch = torch
        self.resolution = options.resolution
        self.shape = (options.resolution, options.resolution)
        self.letterbox = LetterBox(self.shape)
        self.options = options
        self.pose = pose
        self.device = "CPU"
        stem = f"{Path(weights).stem}-{self.resolution}"
        if options.backend == "onnx":
            import onnxruntime as ort

            path = settings.artifact_dir / f"{stem}.onnx"
            self.require(path)
            ort.disable_telemetry_events()
            config = ort.SessionOptions()
            config.intra_op_num_threads = settings.cpu_threads
            config.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), config, providers=["CPUExecutionProvider"])
            tensor = self.session.get_inputs()[0]
            if tuple(tensor.shape) != (1, 3, *self.shape):
                raise ValueError("Regenerate the static ONNX export at the configured resolution")
            self.input_name = tensor.name
            metadata = self.session.get_modelmeta().custom_metadata_map
            names = ast.literal_eval(metadata["names"])
            joints = ast.literal_eval(metadata["kpt_shape"]) if pose else None
            self.infer = self.onnx_infer
        else:
            from openvino import Core

            folder = settings.artifact_dir / f"{stem}_openvino_model"
            self.require(folder / "metadata.yaml")
            metadata = yaml.safe_load((folder / "metadata.yaml").read_text())
            names, joints = metadata["names"], metadata.get("kpt_shape")
            path = next(folder.glob("*.xml"), None)
            if path is None:
                raise FileNotFoundError(f"No OpenVINO XML model in {folder}")
            core = Core()
            available = core.available_devices
            target = options.device
            if target == "AUTO":
                target = "GPU" if "GPU" in available else "CPU"
            self.device = target if target in available else "CPU"
            ir = core.read_model(str(path))
            if tuple(ir.input().shape) != (1, 3, *self.shape):
                raise ValueError("Regenerate the static OpenVINO export at the configured resolution")
            config = {"PERFORMANCE_HINT": "LATENCY"}
            if self.device == "GPU":
                try:
                    self.compiled = core.compile_model(ir, "GPU", config)
                except RuntimeError:
                    self.device = "CPU"
            if self.device == "CPU":
                config["INFERENCE_NUM_THREADS"] = str(settings.cpu_threads)
                self.compiled = core.compile_model(ir, "CPU", config)
            self.output = self.compiled.output(0)
            self.infer = self.openvino_infer
        self.names = check_class_names(names)
        self.joints = joints

    @staticmethod
    def require(path):
        if not path.is_file():
            raise FileNotFoundError(f"Export the model first. Expected {path}")

    def onnx_infer(self, tensor):
        return self.session.run(None, {self.input_name: tensor})[0]

    def openvino_infer(self, tensor):
        return np.array(self.compiled([tensor])[self.output], copy=True)

    def predict(self, images):
        from ultralytics.utils.nms import non_max_suppression
        from ultralytics.utils.ops import scale_boxes, scale_coords

        predictions = []
        for image in images:
            rgb = cv2.cvtColor(self.letterbox(image=image), cv2.COLOR_BGR2RGB)
            tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
            raw = self.torch.from_numpy(self.infer(tensor))
            (result,) = non_max_suppression(
                raw,
                self.options.confidence,
                self.options.iou,
                classes=[0] if self.pose else self.options.class_ids,
                nc=len(self.names),
            )
            result[:, :4] = scale_boxes(self.shape, result[:, :4], image.shape[:2])
            if self.pose and len(result):
                keypoints = result[:, 6:].reshape(len(result), *self.joints)
                keypoints = scale_coords(self.shape, keypoints, image.shape[:2]).tolist()
            else:
                keypoints = [[] for _ in result]
            predictions.append(
                [
                    Detection(tuple(row[:4]), int(row[5]), self.names[int(row[5])], row[4], pose=pose)
                    for row, pose in zip(result.tolist(), keypoints, strict=True)
                ]
            )
        return predictions
