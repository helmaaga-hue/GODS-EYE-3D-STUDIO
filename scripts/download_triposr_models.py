"""Download pinned TripoSR CPU models; verify every byte before use.

The ONNX files are hosted by the Apache-2.0 Modelado project and contain MIT
TripoSR weights plus Apache-2.0 U-2-Net weights. Downloads are first-use only;
the application performs inference locally after this step.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "models" / "triposr"
MODELS = [
    ("triposr-encoder-int8.onnx",
     "https://huggingface.co/alegauss/modelado-models/resolve/e2a71ca284483bcfd16426ae830cfbd1dfeb16c4/triposr-encoder-int8.onnx",
     433359857, "8a94284bc2c914323e17774a247e47de0dd5b3a6843d026c68b2765c68a67cbd"),
    ("triposr-decoder-fp32.onnx",
     "https://huggingface.co/alegauss/modelado-models/resolve/e2a71ca284483bcfd16426ae830cfbd1dfeb16c4/triposr-decoder-fp32.onnx",
     173374, "1604a0dc1903eee485d5a388dd2b4bcac8fad484a96010a797d7c1f40583d985"),
    ("u2net-fp32.onnx",
     "https://huggingface.co/alegauss/modelado-models/resolve/e2a71ca284483bcfd16426ae830cfbd1dfeb16c4/u2net-fp32.onnx",
     175997641, "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"),
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, url: str, expected_size: int, expected_sha: str) -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    target = TARGET / name
    if target.is_file() and target.stat().st_size == expected_size and digest(target) == expected_sha:
        print(f"OK (already verified): {name}")
        return
    temporary = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "GODS-EYE-3D-STUDIO/1.0"})
    print(f"Downloading {name} ({expected_size / 1_000_000:.1f} MB)...")
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
        total = 0
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            output.write(block)
            total += len(block)
            if total > expected_size:
                raise RuntimeError(f"{name}: downloaded file is larger than expected")
            if total % (16 * 1024 * 1024) < len(block):
                print(f"  {total / 1_000_000:.0f} / {expected_size / 1_000_000:.0f} MB")
    if temporary.stat().st_size != expected_size or digest(temporary) != expected_sha:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"{name}: size or SHA-256 verification failed")
    temporary.replace(target)
    print(f"Verified: {target}")


def main() -> int:
    try:
        for item in MODELS:
            download(*item)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("\nAll TripoSR models downloaded and SHA-256 verified.")
    print("Inference runs offline. Total download is about 610 MB.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
