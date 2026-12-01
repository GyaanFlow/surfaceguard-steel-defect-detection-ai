"""Model loading and prediction for the v16 SurfaceGuard models.

Files come from the deploy repo on Hugging Face (same layout the training notebook pushes):
    ensemble.json
    models/<name>/config.json
    models/<name>/model.safetensors
Single model thresholds come from the run repo: reports/variant_<name>.json
Set LOCAL_DEPLOY_DIR to load everything from a local folder instead (used for testing).
"""

from __future__ import annotations

import json
import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

H, W = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
DEPLOY_REPO = os.environ.get("DEPLOY_REPO", "23f1000805/surface-defect-seg-extdata")
RUN_REPO = os.environ.get("RUN_REPO", "23f1000805/defect-seg-run_fold0_v16_5h")
LOCAL_DIR = os.environ.get("LOCAL_DEPLOY_DIR")

NICE = {
    "fpn_convnext_small": "FPN + ConvNeXt-Small",
    "fpn_convnext_small_hr": "FPN + ConvNeXt-Small (high-res 160x1024)",
    "fpn_convnext_small_seed2": "FPN + ConvNeXt-Small (seed 2)",
    "unet_mambaout_tiny": "U-Net + MambaOut-Tiny",
}

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
_locks: dict = {}
_locks_guard = threading.Lock()


class ModelError(RuntimeError):
    """Problem loading files or models. The message is safe to show in the UI."""


def _lock(name):
    with _locks_guard:
        if name not in _locks:
            _locks[name] = threading.Lock()
        return _locks[name]


def fetch(repo: str, path: str, token: str | None = None, tries: int = 3) -> str:
    if LOCAL_DIR:
        p = os.path.join(LOCAL_DIR, path)
        if not os.path.exists(p):
            raise ModelError(f"File not found in local folder: {path}")
        return p
    from huggingface_hub import hf_hub_download
    last = None
    for i in range(tries):
        try:
            return hf_hub_download(repo, path, token=token)
        except Exception as err:
            last = err
            name = type(err).__name__
            if name in ("EntryNotFoundError", "RepositoryNotFoundError", "GatedRepoError", "RemoteEntryNotFoundError"):
                break
            time.sleep(1.5 * (i + 1))
    msg = f"Could not download {path} from {repo} ({type(last).__name__})."
    if "Repository" in type(last).__name__ or "401" in str(last) or "403" in str(last):
        msg += " If the repo is private, add HF_TOKEN in the app secrets."
    raise ModelError(msg)


def read_json(repo, path, token=None):
    with open(fetch(repo, path, token), "r") as f:
        return json.load(f)


def load_ensemble(token=None) -> dict:
    info = read_json(DEPLOY_REPO, "ensemble.json", token)
    if not info.get("models"):
        raise ModelError("ensemble.json has no models listed.")
    for k in ["thresholds"]:
        if k not in info:
            raise ModelError(f"ensemble.json is missing '{k}'.")
    return info


def load_single_thresholds(name, token=None):
    """Tuned thresholds of one model, or None when the report is not reachable."""
    try:
        rep = read_json(RUN_REPO, f"reports/variant_{name}.json", token)
        conf = rep.get("config") or rep.get("tuned")
        if conf and all(c in conf for c in CLASSES):
            return conf
    except Exception:
        pass
    return None


def build_model(name, token=None):
    import segmentation_models_pytorch as smp
    from safetensors.torch import load_file

    cfg = read_json(DEPLOY_REPO, f"models/{name}/config.json", token)
    weights = fetch(DEPLOY_REPO, f"models/{name}/model.safetensors", token)
    try:
        arch = getattr(smp, cfg["arch"])
        net = arch(cfg["encoder"], encoder_weights=None, in_channels=int(cfg.get("in_channels", 1)),
                   classes=int(cfg.get("classes", 4)),
                   aux_params=dict(classes=int(cfg.get("aux_classes", 4)), dropout=0.2, pooling="avg"))
    except Exception as err:
        raise ModelError(f"Could not build {name} ({cfg.get('arch')} / {cfg.get('encoder')}): {err}") from err
    sd = load_file(weights)
    if any(k.startswith("net.") for k in sd):
        sd = {k[4:] if k.startswith("net.") else k: v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if len(missing) > 0:
        raise ModelError(f"Weights of {name} do not match the model ({len(missing)} missing keys).")
    net.eval()
    cfg["params_m"] = round(sum(p.numel() for p in net.parameters()) / 1e6, 1)
    cfg["name"] = name
    return net, cfg


def _views(x, flips):
    out = [x]
    for f in flips:
        if f == "h":
            out.append(torch.flip(x, [3]))
        elif f == "v":
            out.append(torch.flip(x, [2]))
        elif f == "hv":
            out.append(torch.flip(x, [2, 3]))
    return torch.cat(out, 0)


def _unflip(y, flips):
    parts = [y[0:1]]
    for i, f in enumerate(flips, start=1):
        t = y[i:i + 1]
        if f == "h":
            t = torch.flip(t, [3])
        elif f == "v":
            t = torch.flip(t, [2])
        elif f == "hv":
            t = torch.flip(t, [2, 3])
        parts.append(t)
    return torch.cat(parts, 0).mean(0)


@torch.no_grad()
def predict(gray128: np.ndarray, models: list, weights: list, flips: list):
    """gray128: uint8 [128, 800]. models: list of (net, cfg). Returns seg [4,128,800], cls [4]."""
    if gray128.shape != (H, W):
        raise ValueError("image must be resized to 128x800 first")
    base = torch.from_numpy(gray128.astype(np.float32) / 255.0)[None, None]
    seg_sum = torch.zeros(4, H, W)
    cls_sum = torch.zeros(4)
    total = 0.0
    for (net, cfg), wt in zip(models, weights):
        x = (base - float(cfg.get("mean", 0.449))) / float(cfg.get("std", 0.226))
        size = tuple(cfg.get("size", [H, W]))
        if size != (H, W):
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        batch = _views(x, flips)
        with _lock(cfg["name"]):
            out = net(batch)
        seg, cls = out if isinstance(out, (tuple, list)) else (out, None)
        seg = torch.sigmoid(seg)
        if seg.shape[-2:] != (H, W):
            seg = F.interpolate(seg, size=(H, W), mode="bilinear", align_corners=False)
        seg_sum += wt * _unflip(seg, flips)
        if cls is not None:
            cls_sum += wt * torch.sigmoid(cls).mean(0)
        else:
            cls_sum += wt * seg.amax(dim=(2, 3)).mean(0)
        total += wt
    return (seg_sum / total).numpy(), (cls_sum / total).numpy()
