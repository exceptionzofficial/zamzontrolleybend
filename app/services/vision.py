"""Commercial-safe image embedding & zero-retraining product matching service.

Supported backends (permissive licenses only):
  - local_features (default dev/CPU): Pillow (HPND) + NumPy (BSD-3-Clause)
    128-dim L2-normalized spatial color + gradient descriptor. Zero downloads.
  - dinov2_onnx (production Jetson/GPU/CPU): DINOv2-Small (Apache-2.0) running on
    ONNX Runtime (MIT). Requires exported ONNX weights at DINOV2_ONNX_PATH.
"""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.core.config import get_settings


def pack_embedding(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype="<f4").reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.tobytes()


def unpack_embedding(blob: bytes) -> np.ndarray:
    arr = np.frombuffer(blob, dtype="<f4").astype(np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class EmbeddingBackend(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Compute L2-normalized float32 embedding for an image."""


class LocalFeatureEmbeddingBackend(EmbeddingBackend):
    """Lightweight commercial-safe visual descriptor using Pillow + NumPy.

    Combines:
      - Global HSV histograms (24 H + 12 S + 12 V = 48 dims)
      - 2x2 spatial RGB mean/std descriptors (4 * 6 = 24 dims)
      - Center-crop RGB histogram (3 * 8 = 24 dims)
      - Edge gradient orientation histogram (16 dims)
      - Downsampled luminance thumbnail stats (16 dims)
    Total: 128-dim L2-normalized vector.
    """

    name = "local_features_v1"
    dim = 128

    def embed_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_resized = img.resize((96, 96), Image.Resampling.BILINEAR)
        arr = np.asarray(img_resized, dtype=np.float32) / 255.0

        # 1. Global HSV histograms (48)
        hsv_arr = np.asarray(img_resized.convert("HSV"), dtype=np.float32) / 255.0
        h_hist, _ = np.histogram(hsv_arr[:, :, 0], bins=24, range=(0.0, 1.0), density=False)
        s_hist, _ = np.histogram(hsv_arr[:, :, 1], bins=12, range=(0.0, 1.0), density=False)
        v_hist, _ = np.histogram(hsv_arr[:, :, 2], bins=12, range=(0.0, 1.0), density=False)
        hsv_feat = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        hsv_feat = hsv_feat / (hsv_feat.sum() + 1e-6)

        # 2. 2x2 spatial RGB mean & std (24)
        spatial_parts: List[np.ndarray] = []
        for ry in (0, 48):
            for rx in (0, 48):
                patch = arr[ry : ry + 48, rx : rx + 48, :]
                spatial_parts.append(patch.mean(axis=(0, 1)))
                spatial_parts.append(patch.std(axis=(0, 1)))
        spatial_feat = np.concatenate(spatial_parts).astype(np.float32)

        # 3. Center-crop RGB histogram (24)
        center = arr[24:72, 24:72, :]
        c_hists = []
        for ch in range(3):
            hist, _ = np.histogram(center[:, :, ch], bins=8, range=(0.0, 1.0), density=False)
            c_hists.append(hist.astype(np.float32) / (hist.sum() + 1e-6))
        center_feat = np.concatenate(c_hists)

        # 4. Gradient orientation histogram (16)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        gx = np.diff(gray, axis=1, append=gray[:, -1:])
        gy = np.diff(gray, axis=0, append=gray[-1:, :])
        mag = np.sqrt(gx * gx + gy * gy)
        ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)
        grad_hist, _ = np.histogram(ang, bins=16, range=(0.0, 1.0), weights=mag)
        grad_feat = grad_hist.astype(np.float32) / (grad_hist.sum() + 1e-6)

        # 5. 4x4 luminance grid (16)
        lum_grid = np.asarray(
            img_resized.convert("L").resize((4, 4), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ).reshape(-1) / 255.0

        # Weight color/texture moderately so similar products score high
        vec = np.concatenate(
            [
                hsv_feat * 2.5,
                spatial_feat * 1.2,
                center_feat * 2.0,
                grad_feat * 1.5,
                lum_grid * 0.8,
            ]
        ).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec


class DinoV2OnnxEmbeddingBackend(EmbeddingBackend):
    """DINOv2-Small (Apache-2.0) running via ONNX Runtime (MIT)."""

    name = "dinov2_vits14_onnx"
    dim = 384

    def __init__(self, model_path: str) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"DINOv2 ONNX model not found at {self.model_path}. "
                "Export Meta DINOv2-Small (Apache-2.0) to ONNX or use VISION_BACKEND=local_features."
            )
        import onnxruntime as ort  # MIT License

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = ort.get_available_providers()
        selected = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(self.model_path), providers=selected)
        self._input_name = self._session.get_inputs()[0].name

    def embed_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((224, 224), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, 224, 224)
        outputs = self._session.run(None, {self._input_name: tensor})
        # Prefer pooler_output if present (1, 384), else CLS token from last_hidden_state (1, N, 384)
        arr_out = np.asarray(outputs[1] if len(outputs) > 1 and np.asarray(outputs[1]).ndim == 2 else outputs[0], dtype=np.float32)
        if arr_out.ndim == 3:
            vec = arr_out[0, 0, :].reshape(-1)
        elif arr_out.ndim == 2:
            vec = arr_out[0, :].reshape(-1)
        else:
            vec = arr_out.reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec


_cached_backend: Optional[EmbeddingBackend] = None


def get_embedding_backend() -> EmbeddingBackend:
    global _cached_backend
    settings = get_settings()
    if _cached_backend is not None:
        return _cached_backend
    if settings.vision_backend == "dinov2_onnx":
        _cached_backend = DinoV2OnnxEmbeddingBackend(settings.dinov2_onnx_path)
    else:
        _cached_backend = LocalFeatureEmbeddingBackend()
    return _cached_backend


@dataclass
class MatchCandidate:
    product_id: str
    score: float
    photo_id: str


def rank_product_matches(
    query_embedding: np.ndarray,
    gallery: Sequence[Tuple[str, str, bytes]],  # (product_id, photo_id, embedding_blob)
    top_k: int = 3,
    allowed_product_ids: Optional[Iterable[str]] = None,
) -> List[MatchCandidate]:
    """Compare query embedding against stored product reference embeddings.

    Returns best score per product_id sorted descending.
    """
    allowed = set(allowed_product_ids) if allowed_product_ids is not None else None
    best_by_product: dict[str, MatchCandidate] = {}
    for product_id, photo_id, blob in gallery:
        if allowed is not None and product_id not in allowed:
            continue
        if not blob:
            continue
        ref = unpack_embedding(blob)
        score = cosine_similarity(query_embedding, ref)
        existing = best_by_product.get(product_id)
        if existing is None or score > existing.score:
            best_by_product[product_id] = MatchCandidate(
                product_id=product_id,
                score=round(float(score), 4),
                photo_id=photo_id,
            )
    ranked = sorted(best_by_product.values(), key=lambda c: c.score, reverse=True)
    return ranked[:top_k]


def generate_product_card_png(
    title: str,
    subtitle: str,
    bg_hex: str,
    accent_hex: str,
    badge_text: str = "",
    size: int = 384,
) -> bytes:
    """Create a crisp minimalist product illustration PNG for seeded demo SKUs.

    Each product gets a distinctive geometric shape & palette so visual embedding
    similarity behaves meaningfully out of the box in simulator mode.
    """
    img = Image.new("RGB", (size, size), bg_hex)
    draw = ImageDraw.Draw(img)

    # Outer subtle frame
    margin = 20
    draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=28,
        fill="#FFFFFF",
        outline=accent_hex,
        width=6,
    )

    # Distinctive central geometric pack / silhouette
    cx = size // 2
    cy = int(size * 0.43)
    draw.rounded_rectangle(
        [cx - 88, cy - 92, cx + 88, cy + 78],
        radius=22,
        fill=accent_hex,
    )
    # Inner label stripe
    draw.rounded_rectangle(
        [cx - 66, cy - 30, cx + 66, cy + 36],
        radius=10,
        fill="#FFFFFF",
    )
    # Top cap / seal detail
    draw.rounded_rectangle(
        [cx - 38, cy - 110, cx + 38, cy - 82],
        radius=8,
        fill=bg_hex,
        outline=accent_hex,
        width=3,
    )

    try:
        font_lg = ImageFont.truetype("arial.ttf", 26)
        font_sm = ImageFont.truetype("arial.ttf", 19)
        font_badge = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()
        font_badge = ImageFont.load_default()

    # Badge inside label
    label = (badge_text or title[:6]).upper()[:10]
    bbox = draw.textbbox((0, 0), label, font=font_badge)
    lw = bbox[2] - bbox[0]
    draw.text((cx - lw // 2, cy - 8), label, fill=accent_hex, font=font_badge)

    # Title & subtitle below pack
    short_title = title if len(title) <= 22 else title[:20] + "…"
    tb = draw.textbbox((0, 0), short_title, font=font_lg)
    draw.text((cx - (tb[2] - tb[0]) // 2, size - 102), short_title, fill="#111827", font=font_lg)

    sb = draw.textbbox((0, 0), subtitle, font=font_sm)
    draw.text((cx - (sb[2] - sb[0]) // 2, size - 68), subtitle, fill="#4B5563", font=font_sm)

    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()
