"""Image loading, decision rules, RLE, drawing and export helpers.

No torch in this file, so it can be tested on its own.
The rules match the training notebook: probabilities are rounded to 0..255 (the notebook stored them
as uint8) and a class is kept only when
  - the image level probability >= cls_thr,
  - at least `area` pixels are above the strict threshold det_thr,
  - and the mask itself is every pixel above thr.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

H, W = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {"defect_a": "#ef4444", "defect_b": "#f59e0b", "defect_c": "#10b981", "defect_d": "#3b82f6"}
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_SIDE = 32
MAX_SIDE = 8000
MAX_BYTES = 20 * 1024 * 1024


class InputError(ValueError):
    """Bad user input. The message is safe to show in the UI."""


def load_gray_bytes(raw: bytes, name: str = "") -> np.ndarray:
    if raw is None or len(raw) == 0:
        raise InputError("The file is empty.")
    if len(raw) > MAX_BYTES:
        raise InputError("The file is larger than 20 MB.")
    ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
    if ext and ext not in ALLOWED_EXT:
        raise InputError(f"Unsupported file type '{ext}'. Use JPG, PNG, BMP, TIFF or WEBP.")
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
            gray = np.array(img.convert("L"))
        except Exception as err:
            raise InputError("This file is not a readable image.") from err
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h, w = gray.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InputError(f"Image is too small ({w}x{h}). Both sides must be at least {MIN_SIDE} px.")
    if max(h, w) > MAX_SIDE:
        raise InputError(f"Image is too large ({w}x{h}). The longest side must be at most {MAX_SIDE} px.")
    return gray


def aspect_note(gray: np.ndarray) -> str | None:
    h, w = gray.shape
    ratio = w / h
    if ratio < 3 or ratio > 10:
        return (f"This image is {w}x{h} (ratio {ratio:.1f}:1). The models were trained on 800x128 strips (6.25:1), "
                "so results on very different shapes are less reliable.")
    return None


def to_model_size(gray: np.ndarray) -> np.ndarray:
    if gray.shape == (H, W):
        return gray
    interp = cv2.INTER_AREA if gray.shape[0] > H else cv2.INTER_LINEAR
    return cv2.resize(gray, (W, H), interpolation=interp)


@dataclass
class Setting:
    thr: list
    det: list
    area: list
    cls: list

    @classmethod
    def from_config(cls, conf: dict) -> "Setting":
        """conf: {class: {thr, det_thr, area, cls_thr}} as saved in reports/variant_*.json."""
        try:
            thr, det, area, c = [], [], [], []
            for name in CLASSES:
                o = conf[name]
                thr.append(float(o["thr"]))
                det.append(float(o.get("det_thr", o["thr"])))
                area.append(int(o["area"]))
                c.append(float(o["cls_thr"]))
            return cls(thr, det, area, c)
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(f"tuned settings are incomplete: {err}") from err

    def adjusted(self, sensitivity: float = 0.0, area_mult: float = 1.0) -> "Setting":
        """sensitivity > 0 finds more defects, < 0 fewer. 0 and 1.0 keep the tuned values."""
        s = float(np.clip(sensitivity, -0.3, 0.3))
        m = float(np.clip(area_mult, 0.0, 5.0))
        return Setting(
            thr=[float(np.clip(v - s, 0.05, 0.95)) for v in self.thr],
            det=[float(np.clip(v - s, 0.05, 0.99)) for v in self.det],
            area=[int(round(v * m)) for v in self.area],
            cls=[0.0 if v == 0 else float(np.clip(v - s, 0.0, 1.0)) for v in self.cls],
        )

    def table(self) -> list:
        return [{"class": n, "mask threshold": self.thr[k], "strict threshold": self.det[k],
                 "min strict pixels": self.area[k], "image threshold": self.cls[k]} for k, n in enumerate(CLASSES)]


@dataclass
class ClassResult:
    name: str
    detected: bool
    image_prob: float
    max_prob: float
    mean_prob_in_mask: float
    area_px: int
    area_pct: float
    bbox: tuple | None
    rle: str


@dataclass
class Result:
    masks: np.ndarray
    probs: np.ndarray
    classes: list = field(default_factory=list)

    @property
    def found(self) -> list:
        return [c for c in self.classes if c.detected]


def decide(seg_prob: np.ndarray, img_prob: np.ndarray, setting: Setting, out_shape: tuple,
           enabled: list | None = None) -> Result:
    if seg_prob.shape != (4, H, W):
        raise ValueError(f"Unexpected model output shape {seg_prob.shape}")
    enabled = CLASSES if enabled is None else enabled
    q = np.round(np.clip(seg_prob, 0, 1) * 255).astype(np.float32) / 255.0
    oh, ow = out_shape
    masks = np.zeros((4, oh, ow), dtype=bool)
    probs = np.zeros((4, oh, ow), dtype=np.float32)
    rows = []
    for k, name in enumerate(CLASSES):
        drawn = q[k] > setting.thr[k]
        strict = int((q[k] > setting.det[k]).sum())
        keep = name in enabled and strict >= setting.area[k] and float(img_prob[k]) >= setting.cls[k] and drawn.any()
        same = (oh, ow) == (H, W)
        p_full = seg_prob[k] if same else cv2.resize(seg_prob[k], (ow, oh), interpolation=cv2.INTER_LINEAR)
        probs[k] = p_full
        if keep:
            masks[k] = drawn if same else cv2.resize(drawn.astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(bool)
        m = masks[k]
        area = int(m.sum())
        rows.append(ClassResult(name, area > 0, float(img_prob[k]), float(p_full.max()),
                                float(p_full[m].mean()) if area else 0.0, area, 100.0 * area / (oh * ow),
                                bbox_of(m), mask_to_rle(m) if area else ""))
    return Result(masks, probs, rows)


def mask_to_rle(mask: np.ndarray) -> str:
    flat = np.concatenate([[0], mask.T.flatten().astype(np.uint8), [0]])
    edges = np.where(flat[1:] != flat[:-1])[0] + 1
    edges[1::2] = edges[1::2] - edges[::2]
    return " ".join(str(x) for x in edges)


def rle_to_mask(rle: str, h: int = H, w: int = W) -> np.ndarray:
    flat = np.zeros(h * w, dtype=np.uint8)
    nums = str(rle or "").split()
    if len(nums) % 2:
        raise ValueError("RLE must have an even number of values")
    for i in range(0, len(nums), 2):
        start, length = int(nums[i]) - 1, int(nums[i + 1])
        flat[start:start + length] = 1
    return flat.reshape(w, h).T.astype(bool)


def bbox_of(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def dice(pred: np.ndarray, true: np.ndarray):
    total = int(pred.sum()) + int(true.sum())
    if total == 0:
        return None
    return 2.0 * int((pred & true).sum()) / total


def hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def overlay(gray: np.ndarray, masks: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    for k, name in enumerate(CLASSES):
        m = masks[k]
        if not m.any():
            continue
        color = np.array(hex_to_rgb(COLORS[name]), np.float32)
        rgb[m] = rgb[m] * (1 - alpha) + color * alpha
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, tuple(float(v) for v in color), 1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def heatmap(gray: np.ndarray, prob: np.ndarray) -> np.ndarray:
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    p8 = np.round(np.clip(prob, 0, 1) * 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(p8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base, 0.45, heat, 0.55, 0)


def report_dict(image_id: str, result: Result, model_name: str, setting: Setting, tta: bool,
                seconds: float, size: tuple) -> dict:
    return {
        "image_id": image_id,
        "image_size": {"width": size[1], "height": size[0]},
        "model": model_name,
        "tta": tta,
        "inference_seconds": round(seconds, 3),
        "settings": {"mask_threshold": setting.thr, "strict_threshold": setting.det,
                     "min_area": setting.area, "image_threshold": setting.cls},
        "defects": [{"defect_type": c.name, "detected": c.detected, "image_probability": round(c.image_prob, 4),
                     "max_pixel_probability": round(c.max_prob, 4), "area_px": c.area_px,
                     "area_percent": round(c.area_pct, 3), "bbox_xywh": c.bbox, "mask_rle": c.rle}
                    for c in result.classes],
    }


def png_bytes(arr: np.ndarray) -> bytes:
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError("Could not encode PNG")
    return buf.tobytes()


def zip_bytes(image_id: str, gray: np.ndarray, result: Result, report: dict) -> bytes:
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{image_id}_overlay.png", png_bytes(overlay(gray, result.masks)))
        for k, c in enumerate(result.classes):
            z.writestr(f"masks/{image_id}_{c.name}.png", png_bytes(result.masks[k].astype(np.uint8) * 255))
        z.writestr(f"{image_id}_report.json", json.dumps(report, indent=2))
        lines = ["image_id,defect_type,mask_rle"] + [f"{image_id},{c.name},{c.rle}" for c in result.classes]
        z.writestr(f"{image_id}_rle.csv", "\n".join(lines) + "\n")
    return bio.getvalue()
