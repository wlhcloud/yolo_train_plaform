"""GPU vehicle embeddings from the pinned VeRi-776 CLIP-ReID visual encoder."""

import importlib
import json
from pathlib import Path

import cv2
import numpy as np


def reid_spec():
    folder = Path(__file__).resolve().parents[1] / "instance/tracking_models"
    manifest = folder / "vehicle_reid.json"
    if not manifest.is_file():
        raise ValueError("本机尚未安装车辆ReID权重，请先完成模型配置")
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    path = (folder / spec["weights"]).resolve()
    if (
        not path.is_relative_to(folder.resolve())
        or not path.is_file()
        or path.stat().st_size != spec["bytes"]
    ):
        raise ValueError("车辆ReID权重缺失或不完整，请重新安装")
    if spec.get("normalization") != "imagenet" or spec.get("embedding_dim") != 512:
        raise ValueError("车辆ReID模型参数不兼容")
    return {**spec, "path": str(path), "mtime_ns": path.stat().st_mtime_ns}


def reid_available():
    try:
        reid_spec()
        return True
    except (OSError, ValueError, KeyError):
        return False


class VehicleReID:
    """Bound inference memory independently from the detector's frame batch size."""

    def __init__(self, spec=None, batch_size=16):
        # Torch loads the CUDA runtime shared by the installed ONNX Runtime build.
        import torch

        ort = importlib.import_module("onnxruntime")

        if (
            not torch.cuda.is_available()
            or "CUDAExecutionProvider" not in ort.get_available_providers()
        ):
            raise ValueError("车辆ReID需要可用的CUDA推理环境")
        self.spec = spec or reid_spec()
        self.batch_size = batch_size
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            self.spec["path"],
            sess_options=options,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "gpu_mem_limit": 1073741824,
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                )
            ],
        )
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise ValueError("车辆ReID未能使用GPU，已停止以避免静默切换")
        self.input_name = self.session.get_inputs()[0].name
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

    def get_features(self, boxes, image):
        if len(boxes) == 0:
            return np.empty((0, 512), dtype=np.float32)
        height, width = image.shape[:2]
        outputs, offset = [], 0
        while offset < len(boxes):
            count = min(self.batch_size, len(boxes) - offset)
            crops = []
            for box in boxes[offset : offset + count]:
                x1, y1, x2, y2 = np.rint(box).astype(int)
                x1, y1 = np.clip(x1, 0, width - 1), np.clip(y1, 0, height - 1)
                x2, y2 = np.clip(x2, x1 + 1, width), np.clip(y2, y1 + 1, height)
                crop = cv2.cvtColor(
                    cv2.resize(image[y1:y2, x1:x2], (256, 256)), cv2.COLOR_BGR2RGB
                )
                crop = np.transpose(crop.astype(np.float32) / 255, (2, 0, 1))
                crops.append((crop - self.mean) / self.std)
            try:
                features = self.session.run(None, {self.input_name: np.stack(crops)})[0]
            except Exception as error:
                message = str(error).lower()
                if count > 1 and any(
                    word in message
                    for word in [
                        "out of memory",
                        "allocate memory",
                        "cudaerrormemoryallocation",
                    ]
                ):
                    self.batch_size = max(1, count // 2)
                    continue
                raise
            features = np.asarray(features, dtype=np.float32)
            if features.shape != (count, 512) or not np.isfinite(features).all():
                raise ValueError("车辆ReID输出无效，已停止推理")
            norms = np.linalg.norm(features, axis=1, keepdims=True)
            if np.any(norms < 1e-8):
                raise ValueError("车辆ReID输出了空特征")
            outputs.append(features / norms)
            offset += count
        return np.concatenate(outputs, axis=0)
