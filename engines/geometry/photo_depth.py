"""Offline monocular photo depth estimation for GOD'S EYE.

The estimator is an optional ONNX Runtime adapter for MiDaS-small exports.
No network access or cloud fallback is used. A compatible model file must be
placed at models/midas_small.onnx by the user.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image


class DepthModelUnavailable(RuntimeError):
    pass


class MidasSmallOnnxEstimator:
    """CPU-only ONNX adapter for a MiDaS-small 256x256 ONNX model."""

    MODEL_RELATIVE_PATH = Path("models") / "midas_small.onnx"
    INPUT_SIZE = (256, 256)
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, None, :]
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, None, :]

    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path else self.MODEL_RELATIVE_PATH
        self._session = None

    @property
    def available(self) -> bool:
        return self.model_path.is_file()

    def _load(self):
        if not self.available:
            raise DepthModelUnavailable(
                f"مدل آفلاین پیدا نشد: {self.model_path}. "
                "فایل سازگار MiDaS-small ONNX را در این مسیر قرار دهید."
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise DepthModelUnavailable(
                "onnxruntime نصب نیست. برای فعال‌سازی موتور عمق آفلاین، "
                "بسته onnxruntime را نصب کنید."
            ) from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        if len(self._session.get_inputs()) != 1:
            raise ValueError("مدل ONNX باید دقیقاً یک ورودی داشته باشد.")
        return self._session

    def estimate(self, rgb: np.ndarray) -> np.ndarray:
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("ورودی باید تصویر RGB سه‌کاناله باشد.")
        if image.shape[0] < 2 or image.shape[1] < 2:
            raise ValueError("ابعاد تصویر برای تخمین عمق کافی نیست.")
        if not np.isfinite(image).all():
            raise ValueError("تصویر ورودی شامل مقدار نامعتبر است.")

        session = self._session or self._load()
        original_h, original_w = image.shape[:2]
        pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="RGB")
        resized = pil.resize(self.INPUT_SIZE, Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - self.MEAN) / self.STD
        tensor = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)

        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: tensor})
        if not outputs:
            raise RuntimeError("مدل عمق هیچ خروجی‌ای تولید نکرد.")
        depth = np.asarray(outputs[0], dtype=np.float32).squeeze()
        if depth.ndim != 2 or min(depth.shape) < 2:
            raise RuntimeError(f"ابعاد خروجی مدل عمق پشتیبانی نمی‌شود: {depth.shape}")
        if not np.isfinite(depth).all():
            raise RuntimeError("مدل عمق مقادیر نامعتبر تولید کرد.")

        dmin, dmax = float(depth.min()), float(depth.max())
        if dmax - dmin < 1e-8:
            raise RuntimeError("مدل عمق نقشه یکنواخت تولید کرد.")
        depth = (depth - dmin) / (dmax - dmin)
        depth_img = Image.fromarray(np.uint8(np.clip(depth, 0, 1) * 255))
        depth_img = depth_img.resize((original_w, original_h), Image.Resampling.BICUBIC)
        result = np.asarray(depth_img, dtype=np.float32) / 255.0

        # MiDaS predicts relative inverse depth; near objects should be higher.
        return np.ascontiguousarray(np.clip(result, 0.0, 1.0), dtype=np.float32)
