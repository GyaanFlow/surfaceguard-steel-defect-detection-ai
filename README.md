<div align="center">

# 🛡️ SurfaceGuard AI: Steel Defect Detection

**One steel strip image in. Pixel-level masks for four defect types out. Competition-ready RLE in one click.**

Industrial surface defect segmentation for the IITM BS **Deep Learning & Generative AI Project (T3 2026)** Kaggle competition.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://surfaceguard-steel-defect-detection-ai.streamlit.app/)

[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Models-surface--defect--seg-ffcc4d?style=for-the-badge)](https://huggingface.co/23f1000805/surface-defect-seg-extdata)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SMP](https://img.shields.io/badge/segmentation__models__pytorch-0.5.0-0f766e?style=for-the-badge)
![Kaggle](https://img.shields.io/badge/Kaggle%20public-0.75319-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

**[Live app](https://surfaceguard-steel-defect-detection-ai.streamlit.app/)** · **[Model files](https://huggingface.co/23f1000805/surface-defect-seg-extdata)** · **[Training run](https://huggingface.co/23f1000805/defect-seg-run_fold0_v16_5h)** · **[How it works](#-how-it-works)** · **[Results](#-results)** · **[Run locally](#%EF%B8%8F-run-locally)**

</div>

---

## ✨ Highlights

| | |
|---|---|
| 🎯 **Pixel-level masks** | Marks every defective pixel for four defect types (`defect_a` to `defect_d`), not just a yes/no label. |
| 🧪 **Try it in 10 seconds** | Ten built-in example strips (single defects, mixed defects, clean surfaces and test images) run straight away. |
| ✅ **Ground-truth check** | Labelled examples show the true mask next to the prediction, with a dice score per defect type. |
| 🧠 **Five model choices** | The best single model (high-res FPN + ConvNeXt-Small) by default, any of the four v16 networks, or the full 4-model blend. |
| 🎚️ **Live controls** | Sensitivity, minimum area and defect-type filters update the result instantly; the model output is cached, so nothing re-runs. |
| 🔥 **Probability heatmaps** | See where the model is confident for each defect type, including the ones it decided not to report. |
| 📦 **Batch mode** | Up to 30 images at once, a summary table and a `predictions.csv` in the exact `image_id, defect_type, mask_rle` submission format. |
| ⬇️ **Downloads** | Overlay PNG, one PNG mask per class, a JSON report and the RLE rows, all in one zip. |
| 🛟 **Safe by design** | Bad uploads (empty, wrong type, too small or too big) get a plain message; model or download problems never crash the app. |

---

## 🚀 Quick start

1. Open the **[live app](https://surfaceguard-steel-defect-detection-ai.streamlit.app/)**. The first load can take a minute while the free server wakes up and downloads the weights.
2. In **Inspect an image**, pick an example such as *Defect C (several stripes)*.
3. Look at the overlay, the per-class table and the **Ground truth check** below it.
4. Try your own 800 × 128 grayscale strip with **Upload**, or many at once in **Batch inspection**.

> [!NOTE]
> The labelled examples come from the competition training data, which the final models also trained on, so their dice scores look better than on truly unseen images. The honest numbers are in [Results](#-results).

---

## 🧩 The task

Each image is an **800 × 128 grayscale** strip of a steel surface. For each of four defect types the model must output a pixel mask, or an empty mask when that defect is absent. Masks are written as **run-length encoding** (column-major, 1-indexed).

The score is the **mean Dice coefficient** over every (image, defect type) pair. A pair with no defect counts as a perfect 1 only if the prediction is also empty, so false positives on clean images are as costly as missed defects.

| Defect | Colour in app | What it usually looks like |
|---|---|---|
| `defect_a` | 🔴 red | small, faint patches |
| `defect_b` | 🟠 orange | thin, short vertical marks |
| `defect_c` | 🟢 green | the most common type: stripes and scratches of many sizes |
| `defect_d` | 🔵 blue | large, dense regions |

---

## 🧠 How it works

```mermaid
flowchart LR
    A[Steel strip image] --> B[Grayscale · resize to 800 × 128<br/>normalise mean 0.449 / std 0.226]
    B --> C[Encoder-decoder network<br/>FPN / U-Net + ConvNeXt / MambaOut]
    C --> D[Pixel head<br/>4 probability maps]
    C --> E[Image head<br/>4 presence probabilities]
    D --> F[Flip TTA<br/>none · h · v · hv averaged]
    E --> F
    F --> G[Per-class tuned rules]
    G --> H[Masks · overlay · RLE]
```

- **Two heads.** Every network predicts a probability for each pixel *and* a probability that each defect is present anywhere in the image.
- **Test-time augmentation.** The image and its horizontal, vertical and double flips are predicted in one batch, flipped back and averaged.
- **Tuned decision rules.** A defect type is reported only if all three hold:
  1. image-level probability ≥ *image threshold*,
  2. at least *min area* pixels are above a *strict threshold*,
  3. the mask itself is every pixel above the *mask threshold*.

  The thresholds are tuned per class on a held-out split. They remove the tiny false positives that would otherwise ruin the score on clean images.
- **Blend.** The full-blend option averages the per-pixel probabilities of all four networks before the rules are applied.

### Training pipeline

```mermaid
flowchart LR
    P[Competition train set<br/>+ extra labelled data] --> Q[Stratified held-out split]
    Q --> R[4 networks · AMP · AdamW + cosine<br/>Dice + BCE loss · flip / brightness aug]
    R --> S[Pseudo-labels<br/>~1,100 confident test predictions]
    S --> T[Threshold + blend weight tuning<br/>on held-out data]
    T --> U[safetensors + config.json + ensemble.json<br/>pushed to Hugging Face]
    U --> V[Streamlit app loads at start-up]
```

Training ran on Kaggle GPUs with Weights & Biases tracking. Each run saves its checkpoints, per-model tuned thresholds, leaderboard, plots and submissions to a Hugging Face run repo, and pushes a clean deploy package (the one this app reads) to a separate model repo.

---

## 📈 Results

### Models in the app (training run v16)

| Model | Params | Input | Held-out score | Blend weight |
|---|---|---|---|---|
| **FPN + ConvNeXt-Small (high-res)** · *default* | 51.4M | 160 × 1024 | **0.7876** | 0.329 |
| FPN + ConvNeXt-Small (seed 2) | 51.4M | 128 × 800 | 0.7856 | 0.188 |
| FPN + ConvNeXt-Small | 51.4M | 128 × 800 | 0.7813 | 0.188 |
| U-Net + MambaOut-Tiny | 26.6M | 128 × 800 | 0.7670 | 0.296 |
| **4-model blend (mean)** | 180.8M | mixed | **0.7927** | – |

*Held-out score = competition-style score on a held-out validation split, with tuned thresholds and flip TTA.*

### Dice per defect type (blend, on images that contain the defect)

| `defect_a` | `defect_b` | `defect_c` | `defect_d` |
|---|---|---|---|
| 0.5435 | 0.5283 | 0.7524 | 0.8074 |

Types **a** and **b** are small and faint, so a few pixels of error cost a lot of dice; **c** and **d** are larger and easier.

### Kaggle public leaderboard over versions

| Version | v6 | v11 | v12 | **v13** |
|---|---|---|---|---|
| Public score | 0.74496 | 0.74630 | 0.75264 | **0.75319** |

The biggest gains came from stronger encoders (ConvNeXt), the image-level head with per-class rules, a high-resolution model, and blending diverse networks.

---

## 🖥️ Run locally

```bash
git clone https://github.com/GyaanFlow/surfaceguard-steel-defect-detection-ai.git
cd surfaceguard-steel-defect-detection-ai
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` installs the CPU build of PyTorch, so no GPU is needed. One image takes about 2 seconds with the default model and TTA on a normal CPU.

### Configuration

Set these as Streamlit secrets (`.streamlit/secrets.toml`) or environment variables:

| Name | Default | Purpose |
|---|---|---|
| `DEPLOY_REPO` | `23f1000805/surface-defect-seg-extdata` | Hugging Face repo with `ensemble.json` and `models/<name>/{config.json, model.safetensors}` |
| `RUN_REPO` | `23f1000805/defect-seg-run_fold0_v16_5h` | Run repo with per-model tuned thresholds in `reports/variant_<name>.json` |
| `HF_TOKEN` | – | Only needed if the repos are private (a read token is enough) |
| `LOCAL_DEPLOY_DIR` | – | Load everything from a local folder instead of the Hub (offline testing) |

### Deploy on Streamlit Community Cloud (free)

1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io) choose **Create app**, pick the repo and set the main file to `app.py`.
3. Under **Advanced settings**, choose Python 3.11 and add `HF_TOKEN` if the model repos are private.
4. The first build takes about 5 minutes (installing PyTorch).

> [!TIP]
> The full blend keeps four networks (about 180M parameters) in memory. If the free server restarts when you pick it, stay with the default single model, which gives almost the same quality.

---

## 🗂️ Project structure

```
surfaceguard-steel-defect-detection-ai/
├── app.py              # Streamlit UI: inspect, batch, models & results, how it works, about
├── inference.py        # downloads files from the Hub (with retries), builds the models, batched flip-TTA prediction
├── postprocess.py      # image checks, tuned decision rules, RLE encode/decode, overlays, heatmaps, exports (no torch)
├── examples/
│   ├── 01_defect_a_*.jpg … 10_test_*.jpg   # ten example strips
│   └── manifest.json   # labels, descriptions and ground-truth RLE for the examples
├── .streamlit/config.toml
├── requirements.txt
└── README.md
```

---

## 🔄 Updating the live app with a new model

1. Train a new run with the training notebook. At the end it pushes `ensemble.json`, `models/<name>/config.json` and `model.safetensors` to the deploy repo.
2. If the run repo name changes, update `RUN_REPO` (secret or the default in `inference.py`).
3. In Streamlit Cloud, open the app menu and choose **Reboot app** to clear the cache and load the new weights.

Any SMP architecture and timm encoder work, as long as `config.json` gives `arch`, `encoder`, `size`, `mean` and `std`. The app checks that the weights match the model and shows a clear message if they don't.

---

## ⚠️ Limitations and responsible use

- The models only saw **800 × 128 grayscale steel strips** from this competition. Photos of other surfaces, colour images or very different shapes give unreliable results (the app warns when the shape is far off).
- Defect types **a** and **b** are the weakest (dice ≈ 0.53 to 0.54); small or faint defects can be missed.
- This is an **academic research demo**, not a certified inspection system. Don't use it for real quality or safety decisions.
- Uploaded images are processed in memory and not stored.

---

## 🙏 Acknowledgements

- [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) and [timm](https://github.com/huggingface/pytorch-image-models) for the architectures and pretrained encoders.
- [Hugging Face Hub](https://huggingface.co) for model hosting, [Streamlit](https://streamlit.io) for the app, [Weights & Biases](https://wandb.ai) for experiment tracking, [Kaggle](https://www.kaggle.com) for GPUs and the competition.
- The IITM BS Deep Learning & Generative AI course team for the project and dataset.

---

<div align="center">

### Built by **Gaurav Tomar**

Student, IIT Madras BS in Data Science and Applications

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Gaurav%20Tomar-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/gaurav-tomar-630b2a316)
[![GitHub](https://img.shields.io/badge/GitHub-GyaanFlow-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/GyaanFlow)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-23f1000805-ffcc4d?style=for-the-badge)](https://huggingface.co/23f1000805)
[![TDS Portal Solver](https://img.shields.io/badge/More-TDS%20Portal%20Solver-4f46e5?style=for-the-badge&logo=vercel&logoColor=white)](https://tds-portal-solver.vercel.app)

Data pipeline, model training, ensembling, app and deployment by Gaurav Tomar.

If this helped you, please ⭐ the repo and share it with your batch. Found a bug or have an idea? [Open an issue](https://github.com/GyaanFlow/surfaceguard-steel-defect-detection-ai/issues).

<sub>© 2026 Gaurav Tomar. Made for the IITM BS Deep Learning & Generative AI project; not an official course tool.</sub>

</div>
