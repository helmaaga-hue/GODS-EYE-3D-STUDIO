"""CPU-friendly TripoSR single-image to real 3D mesh pipeline.

Model weights are downloaded separately and verified by SHA-256. Inference is offline.
The generated rear surfaces are inferred by the model, not observed in the source photo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import numpy as np
from PIL import Image, ImageFilter
import trimesh

RADIUS = 0.87
DENSITY_THRESHOLD = 25.0
ENCODER_SIZE = 512
DECODER_CHUNK = 65536


class TripoSRUnavailable(RuntimeError):
    """The model files or optional inference dependencies are missing."""


@dataclass
class TripoSRResult:
    mesh: trimesh.Trimesh
    resolution: int
    vertex_count: int
    face_count: int
    watertight: bool
    warnings: list[str] = field(default_factory=list)


class TripoSRONNXEngine:
    """TripoSR encoder + decoder + U2-Net cut-out, all through ONNX Runtime CPU."""

    MODEL_DIR = Path("models") / "triposr"
    FILES = {
        "encoder": "triposr-encoder-int8.onnx",
        "decoder": "triposr-decoder-fp32.onnx",
        "u2net": "u2net-fp32.onnx",
    }

    def __init__(self, model_dir: str | Path | None = None, threads: int = 2):
        self.model_dir = Path(model_dir) if model_dir else self.MODEL_DIR
        self.threads = max(1, min(int(threads), 2))
        self._sessions = {}

    def missing_models(self) -> list[str]:
        return [name for name, filename in self.FILES.items() if not (self.model_dir / filename).is_file()]

    def _session(self, name: str):
        if name in self._sessions:
            return self._sessions[name]
        path = self.model_dir / self.FILES[name]
        if not path.is_file():
            raise TripoSRUnavailable(
                f"مدل {name} پیدا نشد: {path}. ابتدا scripts\\download_triposr_models.py را اجرا کنید."
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise TripoSRUnavailable("برای اجرای TripoSR باید onnxruntime نصب باشد.") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._sessions[name] = session
        return session

    @staticmethod
    def _rgba(source: str | Path | Image.Image | np.ndarray) -> np.ndarray:
        if isinstance(source, (str, Path)):
            image = Image.open(source).convert("RGBA")
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            return np.asarray(image, dtype=np.uint8)
        if isinstance(source, Image.Image):
            image = source.convert("RGBA")
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            return np.asarray(image, dtype=np.uint8)
        arr = np.asarray(source)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError("ورودی باید تصویر RGB یا RGBA باشد.")
        if arr.shape[0] < 2 or arr.shape[1] < 2:
            raise ValueError("ابعاد تصویر کافی نیست.")
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.shape[2] == 3:
            alpha = np.full((*arr.shape[:2], 1), 255, dtype=np.uint8)
            arr = np.concatenate((arr, alpha), axis=2)
        return arr

    @staticmethod
    def _u2net_input(rgb: np.ndarray) -> np.ndarray:
        resized = np.asarray(
            Image.fromarray(rgb, mode="RGB").resize((320, 320), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
        resized /= max(1.0, float(resized.max()))
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return ((resized - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)

    def _cutout(self, rgba: np.ndarray, progress: Callable[[str, float], None] | None) -> np.ndarray:
        rgb = rgba[..., :3]
        alpha = rgba[..., 3].astype(np.float32) / 255.0
        if float(alpha.min()) >= 0.999:
            if progress:
                progress("جدا کردن سوژه از پس‌زمینه با U²-Net", 0.0)
            session = self._session("u2net")
            inp = self._u2net_input(rgb)
            pred = session.run(None, {session.get_inputs()[0].name: inp})[0][0, 0]
            pred = (pred - float(pred.min())) / max(1e-6, float(pred.max() - pred.min()))
            alpha = np.asarray(
                Image.fromarray(np.uint8(np.clip(pred, 0, 1) * 255)).resize(
                    (rgb.shape[1], rgb.shape[0]), Image.Resampling.LANCZOS
                ),
                dtype=np.float32,
            ) / 255.0
        if float(alpha.max()) < 0.05:
            raise ValueError("سوژه در تصویر تشخیص داده نشد؛ تصویر واضح‌تر یا PNG با پس‌زمینه شفاف امتحان کنید.")
        alpha = np.clip((alpha - 0.08) / 0.84, 0, 1)
        ys, xs = np.nonzero(alpha > 0.03)
        if not len(xs):
            raise ValueError("ماسک سوژه خالی است.")
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        rgba_crop = np.dstack((rgb[y0:y1, x0:x1], np.uint8(alpha[y0:y1, x0:x1] * 255)))
        crop = Image.fromarray(rgba_crop, mode="RGBA")
        side = max(crop.size)
        square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        square.alpha_composite(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
        padded_side = max(side, int(round(side / 0.85)))
        padded = Image.new("RGBA", (padded_side, padded_side), (0, 0, 0, 0))
        padded.alpha_composite(square, ((padded_side - side) // 2, (padded_side - side) // 2))
        background = Image.new("RGBA", padded.size, (128, 128, 128, 255))
        background.alpha_composite(padded)
        final = background.convert("RGB").resize((ENCODER_SIZE, ENCODER_SIZE), Image.Resampling.BICUBIC)
        return np.asarray(final, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0

    @staticmethod
    def _points(start: int, stop: int, resolution: int) -> np.ndarray:
        axis = np.linspace(-RADIUS, RADIUS, resolution, dtype=np.float32)
        ids = np.arange(start, stop, dtype=np.int64)
        yz = resolution * resolution
        x = ids // yz
        y = (ids // resolution) % resolution
        z = ids % resolution
        return np.column_stack((axis[x], axis[y], axis[z])).astype(np.float32, copy=False)

    def reconstruct(
        self,
        source: str | Path | Image.Image | np.ndarray,
        resolution: int = 64,
        target_size_mm: float = 200.0,
        progress: Callable[[str, float], None] | None = None,
    ) -> TripoSRResult:
        """Generate a full 3D mesh. Resolution 64 is the low-memory default for older CPUs."""
        if resolution not in (48, 64, 80, 96, 128):
            raise ValueError("resolution must be one of 48, 64, 80, 96, 128")
        if not np.isfinite(target_size_mm) or target_size_mm <= 0:
            raise ValueError("target_size_mm must be positive and finite")
        rgba = self._rgba(source)
        if progress:
            progress("آماده‌سازی تصویر و جداسازی سوژه", 0.02)
        image_tensor = self._cutout(rgba, progress)
        encoder = self._session("encoder")
        decoder = self._session("decoder")
        if progress:
            progress("ساخت نمایش سه‌صفحه‌ای با TripoSR", 0.12)
        enc_input = encoder.get_inputs()[0].name
        triplane = encoder.run(None, {enc_input: image_tensor})[0]
        if triplane.shape != (1, 3, 40, 64, 64):
            raise RuntimeError(f"خروجی encoder نامعتبر است: {triplane.shape}")
        dec_inputs = [item.name for item in decoder.get_inputs()]
        dec_outputs = [item.name for item in decoder.get_outputs()]
        if len(dec_inputs) < 2 or len(dec_outputs) < 2:
            raise RuntimeError("ساختار ورودی/خروجی decoder سازگار نیست.")
        total = resolution ** 3
        density = np.empty(total, dtype=np.float32)
        chunk = DECODER_CHUNK
        for start in range(0, total, chunk):
            stop = min(total, start + chunk)
            points = self._points(start, stop, resolution)
            outputs = decoder.run(
                dec_outputs,
                {dec_inputs[0]: triplane, dec_inputs[1]: points},
            )
            density[start:stop] = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            if progress:
                progress("نمونه‌برداری حجم سه‌بعدی", 0.18 + 0.62 * stop / total)
        volume = density.reshape((resolution, resolution, resolution))
        low, high = float(volume.min()), float(volume.max())
        if not low <= DENSITY_THRESHOLD < high:
            raise RuntimeError(
                f"مدل سطح بسته‌ای پیدا نکرد (چگالی {low:.2f} تا {high:.2f}). "
                "عکس سوژه کامل و واضح، با پس‌زمینه ساده، انتخاب کنید."
            )
        try:
            from skimage.measure import marching_cubes
        except ImportError as exc:
            raise TripoSRUnavailable("برای استخراج مش سه‌بعدی، scikit-image را نصب کنید.") from exc
        if progress:
            progress("استخراج سطح و ساخت مش", 0.82)
        spacing = (2 * RADIUS) / (resolution - 1)
        vertices, faces, _normals, _values = marching_cubes(
            volume, level=DENSITY_THRESHOLD, spacing=(spacing, spacing, spacing),
            gradient_direction="descent", allow_degenerate=False,
        )
        vertices -= RADIUS
        # Query vertex colours in small batches to keep peak RAM bounded.
        colors = np.empty((len(vertices), 3), dtype=np.float32)
        for start in range(0, len(vertices), chunk):
            stop = min(len(vertices), start + chunk)
            pts = np.ascontiguousarray(vertices[start:stop], dtype=np.float32)
            outputs = decoder.run(
                [dec_outputs[1]],
                {dec_inputs[0]: triplane, dec_inputs[1]: pts},
            )
            colors[start:stop] = np.asarray(outputs[0], dtype=np.float32).reshape(-1, 3)
        if progress:
            progress("پاک‌سازی سطح و مقیاس‌بندی میلی‌متری", 0.94)
        vertex_colors = np.uint8(np.clip(colors, 0, 1) * 255)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=True)
        try:
            parts = mesh.split(only_watertight=False)
            if len(parts) > 1:
                largest_area = max(float(part.area) for part in parts)
                parts = [part for part in parts if float(part.area) >= largest_area * 0.05]
                mesh = trimesh.util.concatenate(parts)
        except Exception:
            pass
        try:
            trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=2)
        except Exception:
            pass
        bounds = mesh.bounds
        extent = bounds[1] - bounds[0]
        longest = float(np.max(extent))
        if longest <= 1e-8:
            raise RuntimeError("مش تولیدشده ابعاد معتبری ندارد.")
        mesh.apply_scale(float(target_size_mm) / longest)
        bounds = mesh.bounds
        mesh.apply_translation([-float((bounds[0, 0] + bounds[1, 0]) / 2),
                                -float((bounds[0, 1] + bounds[1, 1]) / 2),
                                -float(bounds[0, 2])])
        warnings = [
            "پشت و بخش‌های پنهان از یک عکس قابل مشاهده نیستند؛ مدل آن‌ها را تخمین می‌زند.",
            "این مش یک مدل سه‌بعدی کامل است، نه برجستگی تختِ آمادهٔ CNC. پیش از حکاکی باید سطح پشت، ضخامت و دسترسی ابزار بررسی شود.",
        ]
        if not mesh.is_watertight:
            warnings.append("مش تولیدشده کاملاً بسته نیست؛ برای ساخت CNC به تعمیر هندسه نیاز دارد.")
        if progress:
            progress("مدل سه‌بعدی آماده شد", 1.0)
        return TripoSRResult(mesh, resolution, len(mesh.vertices), len(mesh.faces), bool(mesh.is_watertight), warnings)

    def release(self) -> None:
        for session in self._sessions.values():
            try:
                session._sess = None
            except Exception:
                pass
        self._sessions.clear()
