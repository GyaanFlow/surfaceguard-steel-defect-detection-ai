"""SurfaceGuard AI - Streamlit demo for industrial surface defect segmentation.

DL GenAI Project T3 2026 (IIT Madras BS Data Science) - Gaurav Tomar (GT)
Run locally:  streamlit run app.py
"""

import hashlib
import io
import json
import os
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import postprocess as pp

st.set_page_config(page_title="SurfaceGuard AI | Surface Defect Segmentation", page_icon=":material/search:",
                   layout="wide", initial_sidebar_state="expanded")

# ------------------------------------------------------------------ project info (edit here)

AUTHOR = {
    "name": "Gaurav Tomar (GT)",
    "program": "IIT Madras - BS in Data Science and Applications",
    "course": "Deep Learning & Generative AI Project, Term 3 2026",
    "linkedin": "https://www.linkedin.com/in/gaurav-tomar-630b2a316",
    "github": "https://github.com/GyaanFlow",
}
LINKS = {
    "Kaggle competition": "https://www.kaggle.com/competitions/industrial-surface-defect-detection",
    "Model files (deploy repo)": "https://huggingface.co/23f1000805/surface-defect-seg-extdata",
    "Training run (v16)": "https://huggingface.co/23f1000805/defect-seg-run_fold0_v16_5h",
}
DEFAULT_MODEL = "fpn_convnext_small_hr"
MAX_BATCH = 30
EXAMPLES_DIR = Path(__file__).parent / "examples"

# held-out validation estimates of the v16 models (strict competition style score)
RESULTS = [
    {"model": "FPN + ConvNeXt-Small (high-res 160x1024)", "key": "fpn_convnext_small_hr", "params (M)": 51.4, "input": "160 x 1024", "held-out score": 0.7876, "blend weight": 0.329},
    {"model": "FPN + ConvNeXt-Small (seed 2)", "key": "fpn_convnext_small_seed2", "params (M)": 51.4, "input": "128 x 800", "held-out score": 0.7856, "blend weight": 0.188},
    {"model": "FPN + ConvNeXt-Small", "key": "fpn_convnext_small", "params (M)": 51.4, "input": "128 x 800", "held-out score": 0.7813, "blend weight": 0.188},
    {"model": "U-Net + MambaOut-Tiny", "key": "unet_mambaout_tiny", "params (M)": 26.6, "input": "128 x 800", "held-out score": 0.7670, "blend weight": 0.296},
    {"model": "4-model blend (mean)", "key": "blend", "params (M)": 180.8, "input": "mixed", "held-out score": 0.7927, "blend weight": None},
]
PER_CLASS_DICE = {"defect_a": 0.5435, "defect_b": 0.5283, "defect_c": 0.7524, "defect_d": 0.8074}
PUBLIC_SCORES = [("v6", 0.74496), ("v11", 0.74630), ("v12", 0.75264), ("v13", 0.75319)]

# ------------------------------------------------------------------ style

st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #1e293b 0%, #334155 55%, #0f766e 100%);
       border-radius: 16px; padding: 22px 28px; color: #f8fafc; margin-bottom: 14px;}
.hero h1 {color: #f8fafc; font-size: 2.0rem; margin: 0 0 4px 0; padding: 0;}
.hero p {color: #cbd5e1; margin: 0; font-size: 1.0rem;}
.hero .tag {display:inline-block; background: rgba(255,255,255,.12); border-radius: 999px;
            padding: 2px 11px; margin: 10px 6px 0 0; font-size: .82rem; color: #e2e8f0;}
.chip {display:inline-block; border-radius: 999px; padding: 3px 12px; margin: 2px 6px 2px 0;
       font-size: .85rem; font-weight: 600; color: white;}
.verdict {border-radius: 12px; padding: 12px 16px; margin: 6px 0 10px 0; font-size: 1.05rem;}
.ok {background: #ecfdf5; border: 1px solid #10b981; color: #065f46;}
.bad {background: #fef2f2; border: 1px solid #ef4444; color: #7f1d1d;}
.muted {color: #64748b; font-size: .88rem;}
.footer {text-align:center; color:#64748b; font-size:.85rem; margin-top: 30px; padding: 14px;
         border-top: 1px solid #e2e8f0;}
</style>
""", unsafe_allow_html=True)


def chip(name, text=None):
    return f'<span class="chip" style="background:{pp.COLORS[name]}">{text or name}</span>'


def legend_html():
    return " ".join(chip(c) for c in pp.CLASSES)


# ------------------------------------------------------------------ secrets / loading

def get_token():
    try:
        if "HF_TOKEN" in st.secrets:
            return st.secrets["HF_TOKEN"]
    except Exception:
        pass
    return os.environ.get("HF_TOKEN")


TOKEN = get_token()


@st.cache_resource(show_spinner=False)
def engine():
    # import here so a missing torch install shows a clear message in the UI
    import inference
    return inference


@st.cache_resource(show_spinner=False)
def ensemble_info():
    return engine().load_ensemble(TOKEN)


@st.cache_resource(show_spinner=False, max_entries=4)
def get_model(name):
    return engine().build_model(name, TOKEN)


@st.cache_data(show_spinner=False)
def single_thresholds(name):
    return engine().load_single_thresholds(name, TOKEN)


def model_keys():
    names = [m["name"] for m in ensemble_info()["models"]]
    keys = list(names)
    if DEFAULT_MODEL in keys:
        keys.remove(DEFAULT_MODEL)
        keys.insert(0, DEFAULT_MODEL)
    return keys + ["blend"]


def model_label(key):
    if key == "blend":
        n = len(ensemble_info()["models"])
        return f"Full blend of {n} models (best score, slower)"
    label = engine().NICE.get(key, key)
    if key == DEFAULT_MODEL:
        label += " - fast, best single"
    return label


def setting_for(key):
    """(Setting, note) for a model choice. Blend uses the ensemble thresholds."""
    info = ensemble_info()
    if key == "blend":
        return pp.Setting.from_config(info["thresholds"]), "tuned for the blend"
    conf = single_thresholds(key)
    if conf:
        return pp.Setting.from_config(conf), "tuned for this model"
    return pp.Setting.from_config(info["thresholds"]), "blend thresholds (model report not reachable)"


def model_names(key):
    info = ensemble_info()
    if key == "blend":
        return [m["name"] for m in info["models"]], [float(m.get("weight", 1.0)) for m in info["models"]]
    return [key], [1.0]


def load_models(key):
    names, weights = model_names(key)
    models = []
    for i, n in enumerate(names):
        with st.spinner(f"Loading {engine().NICE.get(n, n)} ({i + 1}/{len(names)}). First load downloads the weights..."):
            models.append(get_model(n))
    return models, weights


def tta_list(on):
    if not on:
        return []
    try:
        return list(ensemble_info().get("tta") or ["h", "v", "hv"])
    except Exception:
        return ["h", "v", "hv"]


@st.cache_data(show_spinner=False, max_entries=64)
def cached_probs(digest, _gray128, key, tta):
    # digest identifies the image, so the array itself is not hashed
    gray128 = _gray128
    names, weights = model_names(key)
    models = [get_model(n) for n in names]
    t0 = time.time()
    seg, cls = engine().predict(gray128, models, weights, tta_list(tta))
    return seg.astype(np.float32), cls.astype(np.float32), time.time() - t0


def inspect_gray(gray, key, tta):
    g128 = pp.to_model_size(gray)
    digest = hashlib.md5(g128.tobytes()).hexdigest()
    load_models(key)
    return cached_probs(digest, g128, key, tta)


# ------------------------------------------------------------------ examples

@st.cache_data(show_spinner=False)
def load_examples():
    try:
        items = json.loads((EXAMPLES_DIR / "manifest.json").read_text())
    except Exception:
        return []
    out = []
    for e in items:
        p = EXAMPLES_DIR / e.get("file", "")
        if p.exists():
            out.append(e)
    return out


def example_bytes(e):
    return (EXAMPLES_DIR / e["file"]).read_bytes()


# ------------------------------------------------------------------ header

st.markdown(f"""
<div class="hero">
  <h1>SurfaceGuard AI</h1>
  <p>Pixel-level segmentation of four industrial surface defect types on steel strip images.
  Upload an image or pick an example, and the model marks every defective pixel.</p>
  <span class="tag">DL GenAI Project T3 2026</span><span class="tag">IIT Madras BS Data Science</span>
  <span class="tag">by {AUTHOR['name']}</span><span class="tag">PyTorch + segmentation_models_pytorch</span>
</div>
""", unsafe_allow_html=True)

# check the model repo before drawing controls
try:
    INFO = ensemble_info()
    KEYS = model_keys()
    LOAD_ERROR = None
except ModuleNotFoundError as err:
    INFO, KEYS, LOAD_ERROR = None, [], f"A Python package is missing: {err}. Check requirements.txt."
except Exception as err:
    INFO, KEYS, LOAD_ERROR = None, [], str(err)

# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.header("Settings")
    if LOAD_ERROR:
        st.error("Model files are not available right now.")
    else:
        key = st.selectbox("Model", KEYS, index=0, format_func=model_label,
                           help="The high-res FPN is the best single model and runs in a couple of seconds on CPU. "
                                "The blend averages all models and gives the best validation score.")
        if key == "blend":
            st.caption("The blend loads 4 networks (about 180M parameters). The first run takes longer.")
        tta = st.toggle("Flip test-time augmentation", value=True,
                        help="Averages predictions over the image and its horizontal / vertical flips. "
                             "Slightly better masks, about 4x the compute.")
        with st.expander("Detection sensitivity", expanded=False):
            sens = st.slider("Sensitivity", -0.30, 0.30, 0.0, 0.05,
                             help="0 keeps the tuned thresholds. Positive finds more (and fainter) defects, "
                                  "negative only keeps confident ones.")
            area_mult = st.slider("Minimum area multiplier", 0.0, 3.0, 1.0, 0.25,
                                  help="Scales the tuned minimum number of confident pixels per defect.")
            enabled = st.multiselect("Defect types to report", pp.CLASSES, default=pp.CLASSES)
        show_heat = st.toggle("Show probability heatmaps", value=False)
        try:
            base_setting, setting_note = setting_for(key)
            setting = base_setting.adjusted(sens, area_mult)
        except Exception as err:
            st.error(f"Thresholds could not be read: {err}")
            setting, setting_note = None, ""

    st.divider()
    st.markdown(f"**Made by {AUTHOR['name']}**  \n{AUTHOR['program']}")
    st.markdown(f"[LinkedIn]({AUTHOR['linkedin']}) · [GitHub]({AUTHOR['github']})")
    st.caption("Research demo, not a certified inspection system.")

if LOAD_ERROR:
    st.error(f"**The models could not be loaded.**\n\n{LOAD_ERROR}")
    st.info("If you are the owner: check that the deploy repo exists and, if it is private, add `HF_TOKEN` "
            "in the app's Secrets. Then reboot the app.")
    st.stop()

# ------------------------------------------------------------------ result rendering


def class_table(result):
    rows = []
    for c in result.classes:
        rows.append({
            "defect type": c.name,
            "found": "yes" if c.detected else "no",
            "image confidence": round(c.image_prob, 3),
            "max pixel prob": round(c.max_prob, 3),
            "area (px)": c.area_px,
            "area (%)": round(c.area_pct, 2),
            "bounding box (x, y, w, h)": str(c.bbox) if c.bbox else "-",
        })
    return pd.DataFrame(rows)


def show_ground_truth(e, gray, result):
    gt = e.get("ground_truth") or {}
    h, w = gray.shape
    if (h, w) != (pp.H, pp.W):
        return
    true = np.zeros((4, h, w), dtype=bool)
    for k, name in enumerate(pp.CLASSES):
        try:
            true[k] = pp.rle_to_mask(gt.get(name, ""), h, w)
        except Exception:
            pass
    st.markdown("##### Ground truth check")
    c1, c2 = st.columns(2)
    c1.image(pp.overlay(gray, true), caption="Ground truth (label)", width="stretch")
    c2.image(pp.overlay(gray, result.masks), caption="Model prediction", width="stretch")
    rows = []
    for k, name in enumerate(pp.CLASSES):
        d = pp.dice(result.masks[k], true[k])
        rows.append({"defect type": name, "in label": "yes" if true[k].any() else "no",
                     "predicted": "yes" if result.masks[k].any() else "no",
                     "dice": "both empty (correct)" if d is None else f"{d:.3f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Dice = 2 x overlap / (predicted pixels + true pixels). In the competition score an image "
               "and class pair with no defect counts as 1 when the model also predicts nothing.")


def render_result(image_id, gray, key, tta, example=None):
    seg, cls, secs = inspect_gray(gray, key, tta)
    result = pp.decide(seg, cls, setting, gray.shape, enabled)
    found = result.found
    if found:
        chips = " ".join(chip(c.name, f"{c.name} · {c.area_pct:.1f}%") for c in found)
        st.markdown(f'<div class="verdict bad"><b>Defects found:</b> {chips}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="verdict ok"><b>No defect found</b> with the current settings.</div>',
                    unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Defect types", f"{len(found)} / 4")
    m2.metric("Defective area", f"{100.0 * result.masks.any(0).mean():.2f}%", help="Share of the image covered by any defect type.")
    m3.metric("Inference time", f"{secs:.2f} s", help="Model time only; repeated runs on the same image are cached.")
    m4.metric("Image size", f"{gray.shape[1]} x {gray.shape[0]}")

    c1, c2 = st.columns(2)
    c1.image(gray, caption="Input (grayscale)", width="stretch", clamp=True)
    c2.image(pp.overlay(gray, result.masks), caption="Predicted defects", width="stretch")
    st.markdown(legend_html(), unsafe_allow_html=True)

    st.dataframe(class_table(result), hide_index=True, width="stretch")

    if show_heat:
        st.markdown("##### Probability heatmaps")
        st.caption("Brighter = higher probability that the pixel belongs to that defect type.")
        hc = st.columns(2)
        for k, c in enumerate(result.classes):
            hc[k % 2].image(pp.heatmap(gray, result.probs[k]), width="stretch",
                            caption=f"{c.name} · max {c.max_prob:.2f} · {'detected' if c.detected else 'not detected'}")

    if example is not None and example.get("ground_truth"):
        show_ground_truth(example, gray, result)

    report = pp.report_dict(image_id, result, model_label(key), setting, tta, secs, gray.shape)
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download overlay (PNG)", pp.png_bytes(pp.overlay(gray, result.masks)),
                       f"{image_id}_overlay.png", "image/png", width="stretch")
    d2.download_button("Download all (masks, JSON, RLE zip)", pp.zip_bytes(image_id, gray, result, report),
                       f"{image_id}_surfaceguard.zip", "application/zip", width="stretch")
    d3.download_button("Download JSON report", json.dumps(report, indent=2), f"{image_id}_report.json",
                       "application/json", width="stretch")
    with st.expander("RLE output (competition format)"):
        st.caption("Column-major, 1-indexed run-length encoding, exactly as in the Kaggle submission file.")
        st.code("image_id,defect_type,mask_rle\n" + "\n".join(f"{image_id},{c.name},{c.rle}" for c in result.classes),
                language="text")


def safe_run(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except pp.InputError as err:
        st.warning(str(err))
    except Exception as err:
        mod_err = getattr(engine(), "ModelError", None)
        if mod_err and isinstance(err, mod_err):
            st.error(f"Model problem: {err}")
        elif isinstance(err, MemoryError):
            st.error("The server ran out of memory. Try the single model instead of the blend.")
        else:
            st.error("Something went wrong while inspecting this image. Please try another image or setting.")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


# ------------------------------------------------------------------ tabs

tab_inspect, tab_batch, tab_models, tab_how, tab_about = st.tabs(
    ["Inspect an image", "Batch inspection", "Models & results", "How it works", "About"])

with tab_inspect:
    examples = load_examples()
    sources = ["Example images", "Upload", "Camera"] if examples else ["Upload", "Camera"]
    source = st.radio("Image source", sources, horizontal=True, label_visibility="collapsed")

    gray, image_id, example = None, None, None
    if source == "Example images":
        labels = [f"{e.get('label', e['file'])}" for e in examples]
        idx = st.selectbox("Pick an example", range(len(examples)), format_func=lambda i: labels[i])
        example = examples[idx]
        st.caption(f"Image id `{example.get('image_id', '')}` · {example.get('source', '')}")
        try:
            gray = pp.load_gray_bytes(example_bytes(example), example["file"])
            image_id = example.get("image_id") or Path(example["file"]).stem
        except Exception as err:
            st.warning(f"Example could not be read: {err}")
    elif source == "Upload":
        up = st.file_uploader("Upload a surface image (best: 800 x 128 grayscale strip)",
                              type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"])
        if up is not None:
            try:
                gray = pp.load_gray_bytes(up.getvalue(), up.name)
                image_id = Path(up.name).stem[:60] or "upload"
            except pp.InputError as err:
                st.warning(str(err))
    else:
        cam = st.camera_input("Take a photo of a surface")
        if cam is not None:
            try:
                gray = pp.load_gray_bytes(cam.getvalue(), "camera.jpg")
                image_id = "camera"
            except pp.InputError as err:
                st.warning(str(err))

    if gray is None:
        st.info("Choose an example or upload an image to start. Results update live when you change the settings.")
    elif setting is None:
        st.error("Thresholds are missing, so the image cannot be inspected.")
    else:
        note = pp.aspect_note(gray)
        if note:
            st.warning(note)
        safe_run(render_result, image_id, gray, key, tta, example)
        st.caption(f"Model: {model_label(key)} · thresholds: {setting_note}"
                   f"{' · adjusted by sidebar' if (sens != 0 or area_mult != 1 or len(enabled) < 4) else ''}")

with tab_batch:
    st.markdown(f"Upload up to **{MAX_BATCH} images**. You get a summary table, previews, and a CSV in the "
                "competition format `image_id, defect_type, mask_rle` (4 rows per image).")
    files = st.file_uploader("Images", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
                             accept_multiple_files=True, key="batch")
    if files:
        if len(files) > MAX_BATCH:
            st.warning(f"{len(files)} files uploaded; only the first {MAX_BATCH} are inspected.")
            files = files[:MAX_BATCH]
        if st.button(f"Inspect {len(files)} image(s)", type="primary"):
            rows, csv_lines, previews = [], ["image_id,defect_type,mask_rle"], []
            zbuf = io.BytesIO()
            bar = st.progress(0.0, text="Starting...")
            t_all = time.time()
            with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
                for i, f in enumerate(files):
                    image_id = Path(f.name).stem
                    bar.progress(i / len(files), text=f"Inspecting {f.name} ({i + 1}/{len(files)})")
                    try:
                        g = pp.load_gray_bytes(f.getvalue(), f.name)
                        seg, cls, secs = inspect_gray(g, key, tta)
                        res = pp.decide(seg, cls, setting, g.shape, enabled)
                        found = [c.name for c in res.found]
                        rows.append({"image": f.name, "result": "defect" if found else "clean",
                                     "defect types": ", ".join(found) or "-",
                                     "defect area (%)": round(100.0 * float(res.masks.any(0).mean()), 2),
                                     "time (s)": round(secs, 2), "error": ""})
                        csv_lines += [f"{image_id},{c.name},{c.rle}" for c in res.classes]
                        ov = pp.overlay(g, res.masks)
                        z.writestr(f"overlays/{image_id}.png", pp.png_bytes(ov))
                        if len(previews) < 12:
                            previews.append((ov, f.name, found))
                    except Exception as err:
                        msg = str(err) if isinstance(err, pp.InputError) else f"{type(err).__name__}: {err}"
                        rows.append({"image": f.name, "result": "error", "defect types": "-",
                                     "defect area (%)": 0.0, "time (s)": 0.0, "error": msg[:200]})
                z.writestr("predictions.csv", "\n".join(csv_lines) + "\n")
            bar.progress(1.0, text=f"Done in {time.time() - t_all:.1f} s")
            df = pd.DataFrame(rows)
            st.session_state["batch_out"] = (df, "\n".join(csv_lines) + "\n", zbuf.getvalue(), previews)

        if "batch_out" in st.session_state:
            df, csv_text, zip_data, previews = st.session_state["batch_out"]
            n_def = int((df["result"] == "defect").sum())
            n_err = int((df["result"] == "error").sum())
            b1, b2, b3 = st.columns(3)
            b1.metric("Images", len(df))
            b2.metric("With defects", n_def)
            b3.metric("Errors", n_err)
            st.dataframe(df, hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            c1.download_button("Download predictions.csv", csv_text, "predictions.csv", "text/csv",
                               width="stretch")
            c2.download_button("Download overlays + CSV (zip)", zip_data, "surfaceguard_batch.zip",
                               "application/zip", width="stretch")
            if previews:
                st.markdown("##### Previews")
                for ov, name, found in previews:
                    st.image(ov, caption=f"{name} · {', '.join(found) or 'clean'}", width="stretch")

with tab_models:
    st.markdown("### Models in this app (training run v16)")
    st.caption("Held-out score = strict competition style score on a held-out validation split, with tuned "
               "thresholds and flip TTA. The blend averages the per-pixel probabilities of all four networks.")
    st.dataframe(pd.DataFrame(RESULTS).drop(columns=["key"]), hide_index=True, width="stretch",
                 column_config={"held-out score": st.column_config.ProgressColumn(
                     "held-out score", min_value=0.7, max_value=0.8, format="%.4f")})

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Kaggle public leaderboard over versions")
        ps = pd.DataFrame(PUBLIC_SCORES, columns=["version", "public score"]).set_index("version")
        st.bar_chart(ps, y="public score", height=260)
        st.caption(f"Best confirmed public score: **{max(s for _, s in PUBLIC_SCORES):.5f}** (v13, 3-model blend).")
    with c2:
        st.markdown("##### Dice per defect type (blend, defect images only)")
        dc = pd.DataFrame({"dice": PER_CLASS_DICE})
        st.bar_chart(dc, y="dice", height=260)
        st.caption("Defect types a and b are small and faint, so they are the hardest; c and d are larger.")

    if setting is not None:
        st.markdown("##### Thresholds currently in use")
        st.caption(f"{model_label(key)} · {setting_note}. The sidebar sensitivity shifts these values.")
        st.dataframe(pd.DataFrame(setting.table()), hide_index=True, width="stretch")

    with st.expander("Deployment details"):
        st.json({"deploy repo": engine().DEPLOY_REPO, "run repo": engine().RUN_REPO,
                 "ensemble variant": INFO.get("variant"),
                 "models": INFO.get("models"), "tta views": INFO.get("tta"),
                 "validation score (blend)": INFO.get("val_strict")})

with tab_how:
    st.markdown("""
### The task
Each image is a 800 x 128 grayscale strip of a steel surface. For each of four defect types
(`defect_a` to `defect_d`) the model must output a pixel mask, or an empty mask when the defect is not present.
Submissions are scored with the **mean Dice coefficient** over every (image, defect type) pair, and an empty
prediction on an empty pair counts as a perfect 1.

### The pipeline
1. **Pre-processing** - the image is converted to grayscale, resized to 800 x 128 and normalised
   (mean 0.449, std 0.226). The high-res model works on an upscaled 1024 x 160 copy.
2. **Network** - an encoder-decoder segmentation network (FPN or U-Net from `segmentation_models_pytorch`)
   with an ImageNet-pretrained timm encoder (ConvNeXt-Small or MambaOut-Tiny), adapted to 1 input channel.
   It has two heads: a **per-pixel** head (4 probability maps) and an **image-level** head (4 probabilities
   that the defect is present anywhere).
3. **Test-time augmentation** - predictions on the image and its horizontal, vertical and both flips
   are flipped back and averaged.
4. **Decision rules** (tuned per class on validation data). A defect type is reported only if
   - the image-level probability is at least the *image threshold*,
   - at least *min strict pixels* have probability above the *strict threshold*,
   - and then the mask is every pixel above the *mask threshold*.

   These rules remove the many tiny false positives that would otherwise ruin the score on clean images.
5. **Output** - coloured overlay, per-class table, and masks in run-length encoding (column-major, 1-indexed),
   the format used in the Kaggle submission.

### Training (summary)
- 5 hour run on Kaggle GPU, mixed precision, AdamW with cosine schedule, Dice + BCE loss for masks and
  BCE for the image head, flips and brightness/contrast augmentation.
- Extra data and **pseudo-labels** (about 1,100 confident test predictions) were added in the final stage.
- Thresholds and blend weights were chosen on a held-out split, then models were blended by averaging probabilities.

### Limits
The models only saw 800 x 128 steel strip images. Photos of other surfaces, colour images or very
different shapes will give unreliable results.
""")
    st.markdown("Colour legend: " + legend_html(), unsafe_allow_html=True)

with tab_about:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"""
### About this project
**SurfaceGuard AI** is my project for the *{AUTHOR['course']}* in the {AUTHOR['program']} programme.
The goal is automatic visual inspection: find and outline defects on industrial steel surfaces at pixel
level so that faulty sections can be flagged without a person checking every image.

This app lets anyone try the trained models: pick an example (the ones with labels also show a
ground-truth comparison), upload your own image, or inspect a whole batch and download a submission-style CSV.

**What I built**
- Data analysis, training and inference notebooks (Kaggle GPU), experiment tracking and model saving to Hugging Face
- Four segmentation networks plus a weighted blend, with per-class tuned decision rules
- This Streamlit app: live re-thresholding, flip TTA, heatmaps, ground-truth check, batch mode and downloads
""")
        st.markdown("**Links**  \n" + "  \n".join(f"- [{k}]({v})" for k, v in LINKS.items()))
    with c2:
        with st.container(border=True):
            st.markdown(f"""
#### Author
**{AUTHOR['name']}**
{AUTHOR['program']}
{AUTHOR['course']}

[LinkedIn]({AUTHOR['linkedin']})
[GitHub]({AUTHOR['github']})
""")
        with st.container(border=True):
            st.markdown("""
#### Built with
PyTorch · segmentation_models_pytorch · timm · Hugging Face Hub · Streamlit · OpenCV
""")
    st.caption("Disclaimer: this is an academic research demo, not a certified inspection system.")

st.markdown(f"""<div class="footer">SurfaceGuard AI · DL GenAI Project T3 2026 · built by
<a href="{AUTHOR['linkedin']}" target="_blank">{AUTHOR['name']}</a> ·
<a href="{AUTHOR['github']}" target="_blank">GitHub</a></div>""", unsafe_allow_html=True)
