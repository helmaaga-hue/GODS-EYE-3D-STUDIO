"""Cloud image-to-3D adapter using the official Meshy API v2.

This module is optional. It transmits the selected image to Meshy only after the
user explicitly starts the cloud workflow. The API key is never written to disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import trimesh


class MeshyCloudError(RuntimeError):
    """An actionable cloud API, task, download, or mesh error."""


@dataclass
class MeshyCloudResult:
    mesh: trimesh.Trimesh
    resolution: int
    vertex_count: int
    face_count: int
    watertight: bool
    warnings: list[str] = field(default_factory=list)
    task_id: str = ""
    source_label: str = "Meshy 7.5 Cloud"


class MeshyCloudEngine:
    API = "https://api.meshy.ai/openapi/v2"
    MODEL = "meshy-7.5"

    def __init__(self, api_key: str | None = None, timeout: int = 60):
        self.api_key = (api_key or os.environ.get("MESHY_API_KEY", "")).strip()
        self.timeout = max(15, int(timeout))
        if not self.api_key:
            raise MeshyCloudError(
                "کلید API سرویس Meshy وارد نشده است. کلید را از حساب توسعه‌دهنده Meshy بگیرید."
            )

    def _request(self, url: str, method: str = "GET", payload: dict | None = None,
                 timeout: int | None = None) -> tuple[dict, dict]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as response:
                raw = response.read()
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
                return parsed, dict(response.headers.items())
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:1200]
            except Exception:
                detail = str(exc)
            if exc.code in (401, 403):
                raise MeshyCloudError(
                    "Meshy کلید API یا سطح اشتراک را نپذیرفت. کلید را بررسی کنید؛ دسترسی API ممکن است به طرح واجد شرایط نیاز داشته باشد."
                ) from exc
            if exc.code == 402:
                raise MeshyCloudError("اعتبار یا پرداخت حساب Meshy کافی نیست.") from exc
            raise MeshyCloudError(f"خطای HTTP از Meshy ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise MeshyCloudError(f"اتصال به سرویس Meshy برقرار نشد: {exc.reason}") from exc
        except (TimeoutError, json.JSONDecodeError) as exc:
            raise MeshyCloudError(f"پاسخ Meshy نامعتبر یا زمان اتصال تمام شد: {exc}") from exc

    @staticmethod
    def _image_data_uri(source: str | Path | Image.Image | np.ndarray) -> str:
        buffer = io.BytesIO()
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise MeshyCloudError(f"فایل تصویر پیدا نشد: {path}")
            suffix = path.suffix.lower()
            if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
                raise MeshyCloudError("برای ارسال ابری فقط JPG، PNG یا WebP پشتیبانی می‌شود.")
            raw = path.read_bytes()
            mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".png": "image/png", ".webp": "image/webp"}[suffix]
            if len(raw) > 20 * 1024 * 1024:
                raise MeshyCloudError("حجم تصویر بیشتر از سقف ۲۰ مگابایت Meshy است.")
            return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        image = source if isinstance(source, Image.Image) else Image.fromarray(
            np.asarray(source, dtype=np.uint8)
        )
        image = image.convert("RGB")
        image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        image.save(buffer, format="PNG", optimize=True)
        raw = buffer.getvalue()
        if len(raw) > 20 * 1024 * 1024:
            raise MeshyCloudError("حجم تصویر آماده‌شده بیشتر از سقف ۲۰ مگابایت است.")
        return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

    @staticmethod
    def _mesh_from_glb(raw: bytes) -> trimesh.Trimesh:
        loaded = trimesh.load(io.BytesIO(raw), file_type="glb", force="scene", process=True)
        if isinstance(loaded, trimesh.Trimesh):
            mesh = loaded
        elif isinstance(loaded, trimesh.Scene):
            parts = []
            for node in loaded.graph.nodes_geometry:
                transform, geometry_name = loaded.graph.get(node)
                geometry = loaded.geometry.get(geometry_name)
                if isinstance(geometry, trimesh.Trimesh) and len(geometry.faces):
                    piece = geometry.copy()
                    piece.apply_transform(transform)
                    parts.append(piece)
            if not parts:
                raise MeshyCloudError("فایل GLB سرویس مش مثلثی قابل استفاده ندارد.")
            mesh = trimesh.util.concatenate(parts)
        else:
            raise MeshyCloudError("ساختار فایل GLB ناشناخته است.")
        if len(mesh.vertices) < 4 or len(mesh.faces) < 4:
            raise MeshyCloudError("مش دریافتی از سرویس خالی یا ناقص است.")
        if not np.isfinite(mesh.vertices).all():
            raise MeshyCloudError("مش دریافتی مختصات نامعتبر دارد.")
        return mesh

    def reconstruct(self, source, target_size_mm: float = 200.0,
                    progress: Callable[[str, float], None] | None = None,
                    max_wait_seconds: int = 3600) -> MeshyCloudResult:
        if not np.isfinite(target_size_mm) or float(target_size_mm) <= 0:
            raise ValueError("target_size_mm must be positive and finite")
        image_uri = self._image_data_uri(source)
        if progress:
            progress("ارسال تصویر با اجازه کاربر به Meshy Cloud", 0.02)
        created, _ = self._request(
            self.API + "/image-to-3d", "POST",
            {
                "image_url": image_uri,
                "ai_model": self.MODEL,
                "geometry_resolution": "4k",
                "should_texture": False,
                "target_formats": ["glb"],
                "image_enhancement": True,
                "should_remesh": True,
                "target_polycount": 50000,
                "origin_at": "bottom",
            },
        )
        task_id = created.get("id") or created.get("result")
        if not task_id:
            raise MeshyCloudError(f"Meshy شناسه کار برنگرداند: {created}")
        deadline = time.monotonic() + max(60, int(max_wait_seconds))
        task = created
        last_progress = -1
        while True:
            status = str(task.get("status", "")).upper()
            percent = int(task.get("progress") or 0)
            if progress and percent != last_progress:
                progress(f"ساخت مدل در سرور Meshy: {status or 'PENDING'} ({percent}٪)", 0.05 + 0.82 * percent / 100.0)
                last_progress = percent
            if status == "SUCCEEDED":
                break
            if status in ("FAILED", "CANCELED", "CANCELLED"):
                error = task.get("task_error") or {}
                message = error.get("message") if isinstance(error, dict) else str(error)
                raise MeshyCloudError(f"ساخت مدل در Meshy ناموفق شد: {message or status}")
            if time.monotonic() >= deadline:
                raise MeshyCloudError(
                    f"مهلت انتظار پایان یافت؛ شناسه کار {task_id} محفوظ است و می‌توان بعداً وضعیت آن را پیگیری کرد."
                )
            retry = 5
            try:
                task, response_headers = self._request(self.API + f"/tasks/{task_id}")
                retry = int(response_headers.get("Retry-After", "5"))
            except MeshyCloudError:
                raise
            time.sleep(max(2, min(retry, 20)))

        output = task.get("output") or {}
        urls = output.get("model_urls") or {}
        model_url = urls.get("glb")
        if not model_url:
            raise MeshyCloudError("کار Meshy موفق شد اما لینک فایل GLB در خروجی وجود ندارد.")
        if progress:
            progress("دریافت مدل GLB و آماده‌سازی مش", 0.91)
        try:
            with urllib.request.urlopen(model_url, timeout=self.timeout) as response:
                glb_bytes = response.read()
        except Exception as exc:
            raise MeshyCloudError(f"دریافت فایل GLB ناموفق بود: {exc}") from exc
        if not glb_bytes:
            raise MeshyCloudError("فایل GLB دانلودشده خالی است.")
        mesh = self._mesh_from_glb(glb_bytes)
        bounds = mesh.bounds
        extent = bounds[1] - bounds[0]
        longest = float(np.max(extent))
        if not np.isfinite(longest) or longest <= 1e-8:
            raise MeshyCloudError("ابعاد مش ابری معتبر نیست.")
        mesh.apply_scale(float(target_size_mm) / longest)
        bounds = mesh.bounds
        mesh.apply_translation([
            -float((bounds[0, 0] + bounds[1, 0]) / 2.0),
            -float((bounds[0, 1] + bounds[1, 1]) / 2.0),
            -float(bounds[0, 2]),
        ])
        warnings = [
            "این مدل روی سرور Meshy ساخته شده و تصویر انتخابی برای پردازش به سرویس ابری ارسال شده است.",
            "سطوح پشت و نواحی پنهان از یک عکس قابل اندازه‌گیری نیستند و توسط مدل تخمین زده می‌شوند.",
            "برای CNC، تبدیل به نقش‌برجسته تخت و کنترل ضخامت/دسترسی ابزار جداگانه لازم است.",
        ]
        if not mesh.is_watertight:
            warnings.append("مش ابری بسته نیست؛ خروجی ساخت CNC تا تعمیر و اعتبارسنجی کامل مجاز نیست.")
        if progress:
            progress("مدل ابری آماده شد", 1.0)
        return MeshyCloudResult(
            mesh=mesh, resolution=0, vertex_count=len(mesh.vertices),
            face_count=len(mesh.faces), watertight=bool(mesh.is_watertight),
            warnings=warnings, task_id=str(task_id),
        )
