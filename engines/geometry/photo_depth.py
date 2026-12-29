"""Offline MiDaS depth estimation with aspect-preserving input and RGB edge refinement.

This remains monocular relative depth, not true volumetric reconstruction.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter


class DepthModelUnavailable(RuntimeError):
    pass


def guided_refine_depth(rgb: np.ndarray, depth: np.ndarray, radius: int = 4,
                        epsilon: float = 1e-3, strength: float = 0.75) -> np.ndarray:
    """Lightweight guided filter that aligns existing depth transitions to RGB edges."""
    image = np.asarray(rgb, dtype=np.float32)
    src = np.asarray(depth, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3 or src.ndim != 2 or src.shape != image.shape[:2]:
        raise ValueError("rgb must be HxWx3 and depth must match its dimensions")
    if not np.isfinite(image).all() or not np.isfinite(src).all():
        raise ValueError("guided filter input contains non-finite values")
    if radius < 1 or epsilon <= 0 or not 0 <= strength <= 1:
        raise ValueError("invalid guided filter parameters")
    scaled = image / (255.0 if image.max() > 1.0 else 1.0)
    guide = np.clip(scaled @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32), 0, 1)
    src = np.clip(src, 0, 1)
    size = 2 * int(radius) + 1
    mean_i = uniform_filter(guide, size=size, mode="nearest")
    mean_p = uniform_filter(src, size=size, mode="nearest")
    corr_i = uniform_filter(guide * guide, size=size, mode="nearest")
    corr_ip = uniform_filter(guide * src, size=size, mode="nearest")
    var_i = np.maximum(corr_i - mean_i * mean_i, 0)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + float(epsilon))
    b = mean_p - a * mean_i
    refined = uniform_filter(a, size=size, mode="nearest") * guide + uniform_filter(b, size=size, mode="nearest")
    return np.ascontiguousarray(np.clip(src * (1-strength) + np.clip(refined, 0, 1) * strength, 0, 1), dtype=np.float32)


class MidasSmallOnnxEstimator:
    """CPU-only adapter for a 256x256 MiDaS-small ONNX model."""
    MODEL_RELATIVE_PATH = Path("models") / "midas_small.onnx"
    INPUT_SIZE = (256, 256)
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, None, :]
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, None, :]

    def __init__(self, model_path: str | Path | None = None, refine_edges: bool = True):
        self.model_path = Path(model_path) if model_path else self.MODEL_RELATIVE_PATH
        self.refine_edges = bool(refine_edges)
        self._session = None

    @property
    def available(self) -> bool:
        return self.model_path.is_file()

    def _load(self):
        if not self.available:
            raise DepthModelUnavailable(f"مدل آفلاین پیدا نشد: {self.model_path}. فایل سازگار MiDaS-small ONNX را در این مسیر قرار دهید.")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise DepthModelUnavailable("onnxruntime نصب نیست؛ بسته onnxruntime را نصب کنید.") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"])
        if len(self._session.get_inputs()) != 1:
            raise ValueError("مدل ONNX باید دقیقاً یک ورودی داشته باشد.")
        return self._session

    def estimate(self, rgb: np.ndarray) -> np.ndarray:
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2:
            raise ValueError("ورودی باید تصویر RGB سه‌کاناله با ابعاد حداقل ۲×۲ باشد.")
        if not np.isfinite(image).all():
            raise ValueError("تصویر ورودی شامل مقدار نامعتبر است.")
        session = self._session or self._load()
        original_h, original_w = image.shape[:2]
        target_w, target_h = self.INPUT_SIZE
        pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="RGB")
        scale = min(target_w / original_w, target_h / original_h)
        rw = max(2, min(target_w, int(round(original_w * scale))))
        rh = max(2, min(target_h, int(round(original_h * scale))))
        resized = pil.resize((rw, rh), Image.Resampling.BICUBIC)
        # Neutral padding is approximately zero after ImageNet normalization.
        canvas = Image.new("RGB", (target_w, target_h), (123, 116, 103))
        left, top = (target_w-rw)//2, (target_h-rh)//2
        canvas.paste(resized, (left, top))
        arr = (np.asarray(canvas, dtype=np.float32) / 255.0 - self.MEAN) / self.STD
        tensor = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)
        outputs = session.run(None, {session.get_inputs()[0].name: tensor})
        if not outputs:
            raise RuntimeError("مدل عمق هیچ خروجی‌ای تولید نکرد.")
        depth = np.asarray(outputs[0], dtype=np.float32).squeeze()
        if depth.ndim != 2 or min(depth.shape) < 2 or not np.isfinite(depth).all():
            raise RuntimeError(f"خروجی مدل عمق نامعتبر است: {depth.shape}")
        dmin, dmax = float(depth.min()), float(depth.max())
        if dmax-dmin < 1e-8:
            raise RuntimeError("مدل عمق نقشه یکنواخت تولید کرد.")
        depth = (depth-dmin)/(dmax-dmin)
        depth_img = Image.fromarray(np.uint8(np.clip(depth, 0, 1)*255))
        depth_img = depth_img.crop((left, top, left+rw, top+rh)).resize((original_w, original_h), Image.Resampling.BICUBIC)
        result = np.asarray(depth_img, dtype=np.float32)/255.0
        # MiDaS estimates relative inverse depth; near regions should be higher.
        if self.refine_edges:
            result = guided_refine_depth(image, result, radius=4, epsilon=1e-3, strength=0.75)
        return np.ascontiguousarray(np.clip(result, 0, 1), dtype=np.float32)
