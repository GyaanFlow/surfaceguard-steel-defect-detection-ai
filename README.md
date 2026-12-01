# SurfaceGuard AI - Streamlit app

Pixel-level segmentation of 4 industrial surface defect types (DL GenAI Project T3 2026, IIT Madras BS Data Science).
Made by **Gaurav Tomar (GT)** - [LinkedIn](https://www.linkedin.com/in/gaurav-tomar-630b2a316) · [GitHub](https://github.com/GyaanFlow)

## Features
- 4 trained v16 models (FPN/U-Net with ConvNeXt-Small and MambaOut-Tiny encoders) plus the full blend
- Example images, with a ground-truth check (dice per class) for the labelled ones
- Upload or camera input, flip TTA, live sensitivity / min-area controls (no re-run of the model, results are cached)
- Overlay, per-class table, probability heatmaps, PNG masks / JSON / RLE downloads
- Batch mode (up to 30 images) with `image_id, defect_type, mask_rle` CSV
- Model results, how-it-works and about/credits tabs

## Files
| File | Use |
| --- | --- |
| app.py | Streamlit UI |
| inference.py | downloads weights from Hugging Face, builds models, TTA prediction |
| postprocess.py | image checks, decision rules, RLE, drawing, exports (no torch) |
| examples/ | 10 sample images + manifest.json with labels |
| requirements.txt | CPU torch and packages |

## Model files
Loaded at start-up from `23f1000805/surface-defect-seg-extdata` (ensemble.json, models/<name>/config.json,
model.safetensors). Single-model thresholds from `23f1000805/defect-seg-run_fold0_v16_5h/reports/`.

| Setting | Where | Use |
| --- | --- | --- |
| `HF_TOKEN` | Streamlit secrets | only if the HF repos are private (read token) |
| `DEPLOY_REPO`, `RUN_REPO` | env vars | use other repos |
| `LOCAL_DEPLOY_DIR` | env var | load from a local folder instead of the Hub |

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Limits
Trained only on 800 x 128 grayscale steel strips. Research demo, not a certified inspection system.
