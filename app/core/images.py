"""Image normalisation shared by ingestion (captions, thumbnails) and query (LLM input)."""
from __future__ import annotations

import io

from PIL import Image

from app.config import get_settings

Image.MAX_IMAGE_PIXELS = get_settings().max_image_pixels  # decompression-bomb guard


def load(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    return img


def to_bytes(img: Image.Image, fmt: str = "PNG", quality: int = 88) -> bytes:
    buf = io.BytesIO()
    if fmt == "JPEG" and img.mode != "RGB":
        img = img.convert("RGB")
    img.save(buf, format=fmt, **({"quality": quality} if fmt == "JPEG" else {}))
    return buf.getvalue()


def prepare_for_llm(data: bytes, max_side: int = 1568) -> tuple[bytes, str]:
    """Downscale to what vision LLMs actually use; keeps PNG for charts (crisp text)."""
    img = load(data)
    if min(img.size) < 32:
        scale = 32 / max(1, min(img.size))
        img = img.resize((max(32, round(img.width * scale)), max(32, round(img.height * scale))),
                         Image.Resampling.BICUBIC)
    img.thumbnail((max_side, max_side))
    png = to_bytes(img, "PNG")
    # Keep raw bytes <= 2.6 MB so base64 data URI stays safely under Groq's 4 MB cap.
    if len(png) < 2_600_000:
        return png, "image/png"
    return to_bytes(img, "JPEG"), "image/jpeg"


def thumbnail(data: bytes, side: int = 320) -> bytes:
    img = load(data)
    img.thumbnail((side, side))
    return to_bytes(img, "JPEG", quality=80)
