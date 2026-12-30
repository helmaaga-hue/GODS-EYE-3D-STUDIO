"""Download one authorized image and build TripoSR + optional CNC relief on a cloud runner."""
from __future__ import annotations

import argparse
import ipaddress
import json
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAX_IMAGE_BYTES = 20 * 1024 * 1024


def validate_public_https(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ValueError("Image URL must be a public HTTPS URL.")
    host = parts.hostname.lower().rstrip(".")
    if host in {"localhost", "metadata.google.internal"} or host.endswith((".local", ".internal")):
        raise ValueError("Private/internal image hosts are not allowed.")
    try:
        addresses = {ipaddress.ip_address(host)}
    except ValueError:
        try:
            addresses = {
                ipaddress.ip_address(item[4][0].split("%", 1)[0])
                for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            }
        except OSError as exc:
            raise ValueError("Image host could not be resolved.") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("Image URL must resolve only to public IP addresses.")


class PublicHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_image(url: str, destination: Path) -> tuple[int, str]:
    validate_public_https(url)
    opener = urllib.request.build_opener(PublicHttpsRedirectHandler())
    request = urllib.request.Request(
        url, headers={"User-Agent": "GODS-EYE-GitHub-Actions/1.0", "Accept": "image/*"}
    )
    try:
        with opener.open(request, timeout=45) as response:
            final_url = response.geturl()
            validate_public_https(final_url)
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_IMAGE_BYTES:
                raise ValueError("Image is larger than 20 MB.")
            data = bytearray()
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                data.extend(block)
                if len(data) > MAX_IMAGE_BYTES:
                    raise ValueError("Image is larger than 20 MB.")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not download the input image: {exc}") from exc

    import io
    try:
        image = Image.open(io.BytesIO(data))
        image.verify()
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise ValueError("The URL did not return a supported, valid image.") from exc
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=True)
    return len(data), f"{image.width}x{image.height}"


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-url", required=True)
    parser.add_argument("--resolution", type=int, choices=(48, 64, 80, 96, 128), default=96)
    parser.add_argument("--object-size-mm", type=float, default=200.0)
    parser.add_argument("--stock-length-mm", type=float, default=1800.0)
    parser.add_argument("--stock-width-mm", type=float, default=200.0)
    parser.add_argument("--relief-height-mm", type=float, default=20.0)
    parser.add_argument("--base-thickness-mm", type=float, default=8.0)
    parser.add_argument("--relief-resolution", type=int, choices=(128, 192, 256, 320, 384), default=256)
    parser.add_argument("--input", default="cloud-input/source.png")
    parser.add_argument("--output", default="cloud-output")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "started",
        "backend": "TripoSR ONNX CPU on GitHub-hosted runner",
        "image_url_saved": False,
        "model_resolution": args.resolution,
        "object_size_mm": args.object_size_mm,
        "cloud_runner": "GitHub Actions ubuntu-latest",
        "warnings": [
            "Single-image reconstruction infers hidden/rear surfaces; it cannot observe them.",
            "The generated mesh is not automatically certified for CNC machining.",
            "The original image is not included in the output artifact."
        ],
    }
    try:
        input_path = Path(args.input)
        print("Downloading and validating authorized image (URL is not printed)...", flush=True)
        size, image_size = download_image(args.image_url, input_path)
        report["input_image"] = {"bytes": size, "dimensions": image_size}
        report["image_url_saved"] = False

        from engines.ai.triposr_engine import TripoSRONNXEngine
        from engines.geometry.geometry_engine import GeometryConfig, GeometryEngine

        engine = TripoSRONNXEngine(ROOT / "models" / "triposr", threads=4)
        missing = engine.missing_models()
        if missing:
            raise RuntimeError("Missing verified TripoSR weights: " + ", ".join(missing))
        try:
            print(f"Starting TripoSR cloud reconstruction at {args.resolution}^3...", flush=True)
            result = engine.reconstruct(
                input_path,
                resolution=args.resolution,
                target_size_mm=args.object_size_mm,
                progress=lambda stage, fraction: print(
                    f"[{int(float(fraction) * 100):3d}%] {stage}", flush=True
                ),
            )
        finally:
            engine.release()

        mesh = result.mesh
        mesh.export(output_dir / "object.glb")
        mesh.export(output_dir / "object.ply")
        if result.watertight:
            mesh.export(output_dir / "object.stl")
        bounds = np.asarray(mesh.bounds, dtype=float)
        extent = bounds[1] - bounds[0]
        report["object_3d"] = {
            "status": "success",
            "vertices": result.vertex_count,
            "faces": result.face_count,
            "watertight": bool(result.watertight),
            "bounds_mm": extent.tolist(),
            "files": ["object.glb", "object.ply"] + (["object.stl"] if result.watertight else []),
            "warnings": result.warnings,
        }
        print(
            f"3D model complete: {result.vertex_count} vertices, {result.face_count} faces, "
            f"watertight={result.watertight}",
            flush=True,
        )

        try:
            config = GeometryConfig(
                length_mm=args.stock_length_mm,
                width_mm=args.stock_width_mm,
                relief_height_mm=args.relief_height_mm,
                base_thickness_mm=args.base_thickness_mm,
                max_resolution=args.relief_resolution,
                fit_mode="contain",
            )
            print("Projecting AI mesh into flat-backed RELIEF CNC geometry...", flush=True)
            geometry = GeometryEngine().build_from_mesh(mesh, config)
            validation = geometry.validation
            relief_report = {
                "passed": bool(validation.passed),
                "watertight": bool(validation.watertight),
                "winding_consistent": bool(validation.winding_consistent),
                "finite_coordinates": bool(validation.finite_coordinates),
                "has_degenerate_faces": bool(validation.has_degenerate_faces),
                "bounds_ok": bool(validation.bounds_ok),
                "flat_back_ok": bool(validation.flat_back_ok),
                "volume_mm3": float(validation.volume_mm3),
                "vertices": int(validation.vertex_count),
                "faces": int(validation.face_count),
                "errors": validation.errors,
                "warnings": validation.warnings,
                "projection_notes": geometry.notes,
            }
            if validation.passed:
                geometry.mesh.export(output_dir / "relief-cnc.stl", file_type="stl")
                np.save(output_dir / "relief-height-field.npy", geometry.height_field)
                preview = np.uint8(np.clip(geometry.height_field, 0, 1) * 65535).astype(np.uint16)
                Image.fromarray(preview, mode="I;16").save(output_dir / "relief-height-preview.png")
                relief_report["status"] = "success"
                relief_report["file"] = "relief-cnc.stl"
                print("RELIEF CNC STL passed structural geometry validation.", flush=True)
            else:
                relief_report["status"] = "blocked"
                print("RELIEF CNC STL blocked by geometry validation.", flush=True)
            report["relief_cnc"] = relief_report
        except Exception as exc:
            report["relief_cnc"] = {"status": "failed", "error": str(exc)}
            print(f"RELIEF CNC projection failed: {exc}", flush=True)

        report["status"] = "success"
        report["files"] = sorted(path.name for path in output_dir.iterdir() if path.is_file())
        write_json(output_dir / "run-report.json", report)
        summary = [
            "# GOD'S EYE cloud reconstruction",
            "",
            f"- TripoSR status: **{report['object_3d']['status']}**",
            f"- Resolution: **{args.resolution}³**",
            f"- Vertices: **{result.vertex_count:,}**",
            f"- Faces: **{result.face_count:,}**",
            f"- Watertight: **{result.watertight}**",
            f"- CNC relief: **{report.get('relief_cnc', {}).get('status', 'not generated')}**",
            "",
            "The original input image is not included in the artifact.",
            "Single-image hidden surfaces are inferred. A structurally valid relief is not a CAM or machine-safety certification.",
            "",
            "## Files",
            *[f"- {name}" for name in report["files"]],
        ]
        (output_dir / "job-summary.md").write_text("\n".join(summary), encoding="utf-8")
        print("Cloud build completed. See cloud-output/job-summary.md.", flush=True)
        return 0
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        write_json(output_dir / "run-report.json", report)
        (output_dir / "job-summary.md").write_text(
            "# GOD'S EYE cloud build failed\n\n" + report["error"] + "\n",
            encoding="utf-8",
        )
        print(report["error"], file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
