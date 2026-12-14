<h1 align="center">AI Food Recognition</h1>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <img src="assets/hero-light.svg" alt="AI Food Recognition — four deep-learning models on Food-101: a baseline CNN, a ResNet-style CNN, a pretrained EfficientNet-B0 and a CNN + ViT hybrid" width="100%">
  </picture>
</p>

<p align="center">
  <b>One dataset. One test set. Four models, each a deliberate upgrade of the one before it.</b><br>
  A progressive comparison of convolutional and transformer-based classifiers on the
  <a href="https://data.vision.ee.ethz.ch/collections/datasets/food-101/">Food-101</a> benchmark,
  trained end-to-end in a single Colab notebook with zero hand-typed results.
</p>

<p align="center">
  <a href="https://www.python.org"><img alt="Python" src="https://img.shields.io/badge/PYTHON-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"></a>
  <a href="https://pytorch.org"><img alt="PyTorch" src="https://img.shields.io/badge/PYTORCH-2.14.1%2Bcu130-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"></a>
  <a href="https://huggingface.co/docs/timm"><img alt="timm" src="https://img.shields.io/badge/TIMM-1.0.31-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000000"></a>
  <a href="https://colab.research.google.com"><img alt="Google Colab" src="https://img.shields.io/badge/GOOGLE_COLAB-T4_GPU-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=000000"></a>
</p>

<p align="center">
  <a href="https://scikit-learn.org"><img alt="scikit-learn" src="https://img.shields.io/badge/SCIKIT--LEARN-EVAL_METRICS-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=000000"></a>
  <a href="https://www.gradio.app"><img alt="Gradio" src="https://img.shields.io/badge/GRADIO-WEB_DEMO-F97316?style=for-the-badge&logo=gradio&logoColor=white"></a>
  <a href="https://data.vision.ee.ethz.ch/collections/datasets/food-101/"><img alt="Food-101" src="https://img.shields.io/badge/DATASET-FOOD--101-9333EA?style=for-the-badge"></a>
  <img alt="Best model" src="https://img.shields.io/badge/BEST_MODEL-M4_HYBRID_93.48%25-2DA44E?style=for-the-badge">
  <img alt="Reproducible" src="https://img.shields.io/badge/SEED_42-REPRODUCIBLE-8B5CF6?style=for-the-badge">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/foyzurasif59/AI_Food_Recognation/blob/main/AI_Food_Recognation.ipynb">
    <img alt="Open in Colab" src="https://img.shields.io/badge/OPEN_IN_COLAB-RUN_THE_NOTEBOOK-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=000000">
  </a>
  &nbsp;
  <a href="#quickstart"><img alt="Quickstart" src="https://img.shields.io/badge/JUMP_TO-QUICKSTART-0D1117?style=for-the-badge&logo=github&logoColor=white"></a>
</p>

---

**Navigation:** [About](#about-the-project) · [Headline numbers](#headline-numbers) · [How it works](#how-it-works) · [Model ladder](#the-four-model-ladder) · [Results](#results) · [Real-life testing](#real-life-testing) · [Artifacts](#saved-artifacts) · [Web demo](#web-demo) · [Quickstart](#quickstart) · [Methodology](#methodology-and-fairness) · [FAQ](#faq) · [Roadmap](#roadmap) · [Team](#team-and-course)

---

## About the project

Given a photograph of a dish, the system must decide **which dish** it shows. Food is a deliberately hard
version of this problem: the same recipe looks different across restaurants, lighting and camera angles
(high *intra-class variance*), while different dishes can look nearly identical — think *steak tartare*
vs *beef carpaccio* (low *inter-class variance*).

This project does not train one network. It trains **four**, on exactly the same data splits, with exactly
the same training and evaluation code, so that every improvement can be attributed to a specific idea:

1. **M1 — Baseline CNN**: a plain convolutional network, the reference point every later model is measured against.
2. **M2 — ResNet-Style CNN**: adds batch normalisation, residual skip connections, global average pooling and strong regularisation.
3. **M3 — Pretrained EfficientNet-B0**: adds transfer learning from 1.28 M ImageNet photographs, with a two-stage fine-tuning recipe.
4. **M4 — Hybrid CNN + ViT**: fuses EfficientNet-B0 with a Swin-Tiny vision transformer, combining local texture with global layout.

Beyond the leaderboard, the models are stress-tested under realistic photo conditions (low light, blur,
rotation, compression, zoom), run on the authors' own photographs, and inspected with **Grad-CAM**
heat-maps to verify they look at the food — not the plate.

### Dataset facts

| Fact | Value |
|---|---|
| Benchmark | Food-101 (Bossard et al., 2014) |
| Official archive | 101 dishes × 1,000 images · 5.0 GB download |
| Official splits | 75,750 train / 25,250 test images |
| Classes used (default) | 20, drawn by a reproducible random sample (seed 42) |
| Images used | 20,000 (250 test + 750 official-train per class) |
| Working splits | 13,500 train · 1,500 val · **5,000 test (touched exactly once)** |
| Image cache | pre-resized to 256 px shorter side for fast epochs |
| Seed | 42 — data split, init and augmentation order are repeatable |
| Hardware | Google Colab Tesla T4 · mixed-precision (FP16) training |

### Objectives

| | |
|---|---|
| **O1** | Build four models in which every model introduces a clearly stated improvement over the previous one |
| **O2** | Compare them fairly: same data, same splits, same seed, same training/evaluation code |
| **O3** | Evaluate with more than accuracy: Top-5, macro precision/recall/F1, size, speed and training cost |
| **O4** | Test behaviour in realistic conditions (degraded photos, own photos) and inspect attention with Grad-CAM |
| **O5** | Save trained weights and metrics so a web front-end can serve all four models side by side |

### The 20 dishes the models know

`apple_pie` · `beef_tartare` · `bruschetta` · `cannoli` · `chicken_curry` · `chocolate_mousse` ·
`deviled_eggs` · `donuts` · `edamame` · `foie_gras` · `fried_rice` · `frozen_yogurt` · `hot_dog` ·
`nachos` · `omelette` · `pork_chop` · `poutine` · `risotto` · `steak` · `takoyaki`

> The networks are **closed-set** classifiers: a photo of a dish outside this list will still receive one
> of these labels, often with misleading confidence. Predictions below **40 % confidence** are therefore
> flagged as *not sure* in both the notebook and the web demo.

## Headline numbers

All figures below are produced by the notebook's own evaluation cells on the untouched 5,000-image test set.
Nothing is typed in by hand.

| | M1 Baseline CNN | M2 ResNet-Style | M3 EfficientNet-B0 | **M4 Hybrid CNN+ViT** |
|---|---|---|---|---|
| **Test Top-1** | 35.18 % | 70.92 % | 87.82 % | **93.48 %** |
| **Test Top-5** | 73.54 % | 94.52 % | 98.42 % | **99.22 %** |
| Macro F1 | 34.57 % | 70.74 % | 87.82 % | **93.46 %** |
| Parameters | 2.34 M | 2.80 M | 4.03 M | 32.59 M |
| Model size | 9.4 MB | 11.2 MB | 16.4 MB | 130.7 MB |
| CPU latency / image | 19.7 ms | 19.3 ms | 34.5 ms | 213.7 ms |

- Each upgrade is a **clear improvement** (larger than the ≈1.5 pp noise floor of the 95 % confidence interval):
  **M1 → M2 +35.74 pp · M2 → M3 +16.90 pp · M3 → M4 +5.66 pp**
- Total gain from first to last model: **+58.30 percentage points**
- Most robust to degraded photos: **M4 keeps 94 %** of its clean accuracy (M1 keeps 75 %)
- The single most damaging condition on average: **blur** (camera shake / missed focus)

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg">
    <img src="assets/pipeline-light.svg" alt="Pipeline: Food-101 archive, seed-42 class subset, resized cache, official splits, augmentation, four-model training ladder, single evaluation pass, exported checkpoints and metrics, Gradio demo" width="100%">
  </picture>
</p>

1. **Download & subset** — `torchvision` fetches the official Food-101 archive; a seeded random draw picks
   20 of the 101 classes (random rather than "first N alphabetically", so the subset is not biased towards
   dishes whose names start with the same letters).
2. **Resize cache** — every selected image is resized *once* (LANCZOS, shorter side 256 px) onto Colab's fast
   local disk. Later epochs read the small files, which speeds up data loading several times without changing
   the experiment.
3. **Stratified split** — the official training list is split 90/10 into train and validation, class-stratified.
   The official test list is left untouched until Section 9 of the notebook.
4. **Augmentation** — applied to *training images only*: `none` (M1), `medium` random-resized-crop + flip +
   mild colour jitter (M3/M4), `strong` TrivialAugment + Random Erasing (M2).
5. **Four training runs** — identical loader, seed, loss and evaluation code; only the architecture and its
   own recipe differ. Best weights are selected by **validation** Top-1, never by the last epoch.
6. **One evaluation pass** — all four models face the same untouched test set; the notebook reports Top-1/Top-5,
   macro precision/recall/F1, test loss, parameter count, file size, training time and CPU/GPU latency.
7. **Export** — best weights (`m1.pt` … `m4.pt`), full training histories, `metrics.json` and
   `summary_table.csv` are saved to Google Drive for the web demo.

## The four-model ladder

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ladder-dark.svg">
    <img src="assets/ladder-light.svg" alt="Ascending four-step ladder: M1 baseline CNN 35.18 percent, M2 ResNet-style 70.92 percent, M3 EfficientNet-B0 87.82 percent, M4 hybrid CNN plus ViT 93.48 percent, total gain 58.30 percentage points" width="100%">
  </picture>
</p>

### Model 1 — Baseline CNN (35.18 %)

The reference point, with the minimum of ingredients:

- **Feature extractor:** four blocks of `Conv(3×3) → ReLU → MaxPool(2×2)` widening channels
  3 → 32 → 64 → 128 → 128 while shrinking the image 128 px → 8 px.
- **Classifier:** flatten the 128×8×8 map, then two dense layers (8192 → 256 → classes).
- **Deliberately missing:** batch norm, dropout, augmentation, residual connections, pretrained knowledge.
- **Result:** best validation Top-1 **32.13 %** at epoch 6 (early-stopped at 11 with patience 5),
  test Top-1 **35.18 %** — and a **+9.5 pp train–validation gap**: the classic signature of a network
  memorising its training set.

### Model 2 — ResNet-Style CNN (70.92 %)

| Upgrade over M1 | Why it helps |
|---|---|
| Residual skip connections (He et al., 2016) | each block outputs `F(x) + x`, so gradients flow through the skip path — depth trains without vanishing gradients |
| Batch normalisation | stabilises and speeds up learning |
| Global average pooling | replaces M1's 8192-wide flatten, removing the main source of memorisation |
| Dropout 0.3 | no single neuron can be relied upon |
| Strong augmentation | random crops + TrivialAugmentWide + Random Erasing — the net never sees the same pixels twice |
| Label smoothing 0.1 | softens targets to fight Food-101's training label noise |
| AdamW + OneCycle (max LR 3e-3) | warm-up/decay schedule; correct weight decay |

Architecture: 3×3 stride-2 stem, then four stages of two residual blocks each (32/64/128/256 channels),
global average pooling, dropout, one linear layer. Still trained **from random weights** — the +35.74 pp
over M1 comes from architecture and recipe alone. Note the **negative (−4.5 pp) train–val gap**: training
accuracy is measured on distorted images and can legitimately sit below clean-image validation accuracy.

### Model 3 — Pretrained EfficientNet-B0 (87.82 %)

Transfer learning replaces from-scratch feature discovery: EfficientNet-B0 (Tan & Le, 2019) already knows
edges, textures and surfaces from ImageNet, so only the top of the network needs to adapt. Input rises to
**224×224**, the resolution the architecture was designed for.

Two-stage recipe (identical for M4, so the M4 − M3 difference is pure architecture):

1. **Stage 1 — feature extraction (3 epochs):** backbone frozen (batch-norm stats pinned via eval mode);
   only the new dropout+linear head trains at LR 1e-3.
2. **Stage 2 — fine-tuning (9 epochs):** the **top 40 %** of backbone tensors unfreeze at LR 1e-4 with
   cosine decay to 1e-6 (head at 5× that rate) — gently specialising high-level features without
   destroying what ImageNet taught.

The effect is immediate: **74.9 % validation accuracy after the very first epoch** — M1 and M2 needed
dozens of epochs to reach that level.

### Model 4 — EfficientNet-B0 + Swin-Tiny Hybrid (93.48 %) — *best model*

Convolution and self-attention see images differently:

- the **CNN branch** (EfficientNet-B0, 1280-d) excels at *local texture*: pastry crust, grill marks, sesame seeds, glossy sauce;
- the **ViT branch** (Swin-Tiny, 768-d) relates distant patches through *shifted-window self-attention*: plate vs bowl, stacked layers, ingredient layout.

Both pretrained branches run **in parallel on the same photo**; their pooled features are concatenated
(1280 + 768 = 2048-d) and classified by a fusion head `Linear(2048→512) → BatchNorm → ReLU → Dropout(0.4) → Linear(512→20)`.
The recipe is **identical to M3** in every respect, so the **+5.66 pp** is attributable to the second
backbone. The price is explicit: **8.08× the parameters** and **6.20× the CPU latency** of M3.

<details>
<summary><b>Full hyper-parameter configuration (as run)</b></summary>

| Setting | M1 Baseline | M2 ResNet-Style | M3 EfficientNet-B0 | M4 Hybrid |
|---|---|---|---|---|
| Input size | 128×128 | 128×128 | 224×224 | 224×224 |
| Batch size | 64 | 64 | 32 | 32 |
| Optimiser | Adam | AdamW + OneCycle | AdamW | AdamW |
| Learning rate | 1e-3 | max 3e-3, wd 0.05 | stage 1: 1e-3 · stage 2: 1e-4 (head ×5, cosine) | same as M3 |
| Epochs planned / run | 15 / 11 (early stop) | 30 / 30 | 12 / 12 | 12 / 12 |
| Augmentation | none | strong | medium | medium |
| Label smoothing | — | 0.1 | 0.1 | 0.1 |
| Dropout | — | 0.3 | 0.3 (head) | 0.4 (fusion head) |
| Fine-tune unfreeze | — | — | top 40 % | top 40 % of both branches |
| Parameters | 2,343,380 | 2.80 M | 4,033,168 | 32,587,274 |

</details>

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
    <img src="assets/results-light.svg" alt="Grouped bar chart of test Top-1 and Top-5 accuracy for the four models: 35.18/73.54, 70.92/94.52, 87.82/98.42, 93.48/99.22 with upgrade deltas" width="100%">
  </picture>
</p>

### Accuracy and quality (test set, 5,000 images)

| Model | Top-1 (%) | Top-5 (%) | Macro P (%) | Macro R (%) | Macro F1 (%) | Test loss | Val Top-1 (%) |
|---|---|---|---|---|---|---|---|
| M1 Baseline CNN | 35.18 | 73.54 | 36.67 | 35.18 | 34.57 | 2.13 | 32.13 |
| M2 ResNet-Style | 70.92 | 94.52 | 70.87 | 70.92 | 70.74 | 1.00 | 66.67 |
| M3 EfficientNet-B0 | 87.82 | 98.42 | 87.90 | 87.82 | 87.82 | 0.49 | 83.93 |
| **M4 Hybrid CNN+ViT** | **93.48** | **99.22** | **93.47** | **93.48** | **93.46** | **0.30** | **90.53** |

### Cost (measured on the same Colab machine)

| Model | Params (M) | Size (MB) | Epochs run | Best epoch | Train time (min) | CPU latency (ms) | GPU latency (ms) |
|---|---|---|---|---|---|---|---|
| M1 Baseline CNN | 2.34 | 9.4 | 11 | 6 | 5.5 | 19.7 | 0.6 |
| M2 ResNet-Style | 2.80 | 11.2 | 30 | 30 | 19.6 | 19.3 | 2.2 |
| M3 EfficientNet-B0 | 4.03 | 16.3 | 12 | 10 | 14.6 | 34.5 | 8.3 |
| M4 Hybrid CNN+ViT | 32.59 | 130.7 | 12 | 12 | 17.4 | 213.7 | 27.3 |

### Reading the numbers

- **Effect of each upgrade** (change in test Top-1, with the notebook's automatic verdicts):
  M1 → M2 **+35.74 pp** (clear) · M2 → M3 **+16.90 pp** (clear) · M3 → M4 **+5.66 pp** (clear).
  Total: **+58.30 pp**.
- **Statistical uncertainty:** with n = 5,000 the approximate 95 % confidence interval of each Top-1 is
  **±1.0 pp**; differences smaller than about **1.5 pp** between two models should not be over-interpreted.
- **Over-fitting check** (train − validation accuracy at the selected epoch): M1 **+9.5 pp** (moderate),
  M2 **−4.5 pp** (augmentation active — harmless), M3 **+11.4 pp** (moderate), M4 **+9.2 pp** (moderate).
- **Validation vs test consistency:** test − validation = +3.05 / +4.25 / +3.89 / +2.95 pp — the validation
  sets were not over-used for model selection (M2's +4.25 pp is the only value the notebook flags to watch).
- **Cost of accuracy:** M2 → M3 costs ×1.44 parameters and ×1.79 CPU latency for +16.90 pp;
  M3 → M4 costs ×8.08 parameters and ×6.20 latency for +5.66 pp — the engineering trade-off is explicit,
  not hidden.

### Which dishes are hard?

The best model's (M4) hardest classes by F1: **pork chop (81 %)**, **steak (85 %)**, **foie gras (86 %)** —
exactly the visually similar, brown-meat dishes. Its most frequent confusions:

| True dish | Predicted as | Images | Share of that dish |
|---|---|---|---|
| pork_chop | steak | 28 | 11.2 % |
| steak | pork_chop | 22 | 8.8 % |
| risotto | fried_rice | 14 | 5.6 % |
| pork_chop | foie_gras | 10 | 4.0 % |
| foie_gras | pork_chop | 8 | 3.2 % |

## Real-life testing

A benchmark score is not enough: users photograph food under bad light, with shaky hands, at odd angles,
and messaging apps recompress the image. The notebook therefore re-runs the same 800 test images
(40 per class) through **six realistic corruptions** — with **no retraining** — and measures how much
clean accuracy survives.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/robustness-dark.svg">
    <img src="assets/robustness-light.svg" alt="Stress conditions: clean, low light, over-exposed, blurry, rotated 25 degrees, zoomed-in, heavy JPEG; retention bars M1 75 percent, M2 86, M3 86, M4 94" width="100%">
  </picture>
</p>

| Condition | Simulates | Transformation |
|---|---|---|
| Low light | dim restaurant | brightness × 0.45 |
| Over-exposed | flash / bright window | brightness × 1.8 |
| Blurry — *most damaging* | camera shake, missed focus | Gaussian blur, radius 3 |
| Rotated 25° | tilted phone | rotation |
| Zoomed-in | dish fills the frame | central 60 % crop |
| Heavy JPEG | image forwarded through chat apps | JPEG quality 15 |

**Average clean-accuracy retention:** M1 **75 %** · M2 **86 %** · M3 **86 %** · **M4 94 %**.
The hybrid is not only the most accurate — it is also the most dependable when the photo is not perfect.

### Your own photographs

The notebook accepts any photo (upload prompt or `my_photos/` on Drive), honours EXIF phone orientation,
and prints the **top-3 predictions of all four models** with confidences. Predictions below **40 %**
confidence are labelled *not sure* — an honest admission of the closed-set limitation described above.

### Where the models look: Grad-CAM

Grad-CAM (Selvaraju et al., 2017) back-propagates the predicted-class score to the last convolutional
feature maps, weights each channel by its mean gradient, and overlays the positive weighted sum on the
photo. Red regions are the evidence the network relied on. The notebook compares M3 and M4 on four test
images; for the hybrid, the map is computed on its **CNN branch** (the transformer has no convolutional
feature map), so it visualises the CNN's share of the evidence.

## Saved artifacts

Everything needed by the web front-end is written to Google Drive (`MyDrive/Food101_Project/`):

| File | Contents | Size |
|---|---|---|
| `checkpoints/m1.pt` | M1 best weights (by validation Top-1) | 9.4 MB |
| `checkpoints/m2.pt` | M2 best weights | 11.2 MB |
| `checkpoints/m3.pt` | M3 best weights | 16.4 MB |
| `checkpoints/m4.pt` | M4 best weights | 130.7 MB |
| `results/m1..m4_history.json` | per-epoch loss / accuracy / LR histories | <0.1 MB |
| `results/metrics.json` | dataset facts, per-model metrics, per-class F1, full training histories, robustness table | <0.1 MB |
| `results/summary_table.csv` | the complete comparison table | <0.1 MB |

`metrics.json` keys the models as `m1…m4` and stores `test_top1`, `test_top5`, `macro_f1`,
`params_millions`, `cpu_latency_ms`, `per_class_f1`, `history`, and more — enough to rebuild the demo
UI and the charts without retraining.

## Web demo

Section 14 of the notebook turns the artifacts into a **Gradio** application — four models answering a
single uploaded photo **side by side**, each panel showing its top-3 dishes with confidence bars, a
*"not sure"* warning below 40 % confidence, inference time, and its measured test accuracy.

- **Self-contained:** the demo cells re-declare the four model classes and load only `checkpoints/*.pt`
  and `results/metrics.json` — no dataset download and no retraining. Run cells 14.1–14.3 and nothing else.
- **Any device:** `demo.launch(share=True)` prints a public `*.gradio.live` link that works on phones
  (including the camera) while the Colab session stays open — at most about a week.
- **Honest limitation:** a dish outside the 20 known classes still gets one of their labels.

## Quickstart

<a href="https://colab.research.google.com/github/foyzurasif59/AI_Food_Recognation/blob/main/AI_Food_Recognation.ipynb">
  <img alt="Open AI_Food_Recognation.ipynb in Google Colab" src="https://img.shields.io/badge/OPEN_AI_Food_Recognation.ipynb_IN_COLAB-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=000000">
</a>

**On Google Colab (recommended — free T4 GPU):**

1. Open the notebook with the button above (or in Colab: `File → Upload notebook`).
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all`. First run downloads Food-101 (5.0 GB, ≈3 min) and builds the resized cache (≈2–3 min).
4. Total training for all four models: **≈ 1 hour** on a T4. Checkpoints on Drive make re-runs resume instead of retrain.

**Locally:**

```bash
git clone https://github.com/foyzurasif59/AI_Food_Recognation.git
cd AI_Food_Recognation
pip install torch torchvision timm seaborn scikit-learn pandas matplotlib pillow gradio
jupyter notebook AI_Food_Recognation.ipynb   # expects a CUDA GPU for reasonable speed
```

**Configuration knobs** (all in one config cell):

| Knob | Default | Meaning |
|---|---|---|
| `NUM_CLASSES` | 20 | number of dishes; set to `101` for the full benchmark (much longer training) |
| `VAL_RATIO` | 0.10 | share of the official train split held back for validation |
| `ROBUST_PER_CLASS` | 40 | test images per class used in the robustness stress test |
| `CACHE_SIZE` | 256 | shorter side (px) of the resized image cache |
| `RESUME` | `True` | reuse saved Drive checkpoints instead of retraining |
| `SEED` | 42 | fixed for splits, init and augmentation |

> Tip: the dataset and cache deliberately live on **local** Colab disk (re-creatable), while checkpoints,
> metrics and personal photos live on **Google Drive** (survive disconnects).

## Methodology and fairness

```mermaid
flowchart LR
    A["Food-101 archive<br/>75,750 train / 25,250 test"] --> B["seed-42 subset<br/>20 dishes, 20,000 images"]
    B --> C["resized cache<br/>256 px shorter side"]
    C --> D["stratified split<br/>13,500 / 1,500 / 5,000"]
    D --> E{"four runs<br/>identical code, seed 42"}
    E --> F["M1 Baseline CNN"]
    E --> G["M2 ResNet-Style"]
    E --> H["M3 EfficientNet-B0"]
    E --> I["M4 CNN + ViT hybrid"]
    F --> J["one evaluation pass<br/>on the untouched test set"]
    G --> J
    H --> J
    I --> J
    J --> K["checkpoints + metrics.json"]
    K --> L["Gradio side-by-side demo"]
```

Rules that make the comparison trustworthy:

- **Identical data pipeline** for all models — same cache, same splits, same seed, same normalisation
  (ImageNet mean/std, required by the pretrained models and harmless to the others).
- **Identical evaluation code** — one `evaluate()` and one `measure_latency()` used everywhere.
- **Best-epoch selection on validation only**; early stopping with patience on validation Top-1.
- **M3 and M4 share one recipe** (same LR, epochs, freezing, unfreezing) so their difference isolates
  the architecture.
- **Mixed precision (AMP)** on GPU with a gradient scaler; `cudnn.benchmark` enabled; tiny run-to-run
  differences from non-deterministic GPU kernels are acknowledged in the notebook.
- **Augmentation only on training images**; validation and test are never augmented.
- **The official test set is evaluated exactly once**, after all training decisions are closed.

## FAQ

<details>
<summary><b>Why only 20 of the 101 classes?</b></summary>

Four full training runs must fit inside a free Colab session. A seeded random sample of 20 classes
(20,000 images) keeps the experiment repeatable and still genuinely fine-grained, while `NUM_CLASSES = 101`
switches to the complete benchmark when more compute is available.
</details>

<details>
<summary><b>Why is M2's training accuracy <i>below</i> its validation accuracy?</b></summary>

M2 trains with heavy augmentation and dropout, so its training accuracy is measured on distorted images
while validation uses clean ones. A negative train–validation gap is therefore expected and harmless —
it is evidence the regularisation is doing its job.
</details>

<details>
<summary><b>Is the hybrid worth 8× the parameters?</b></summary>

For raw accuracy on this subset, yes: +5.66 pp beyond M3, the best robustness (94 % retention) and the
highest Top-5 (99.22 %). For a latency- or size-constrained deployment, M3 is the better accuracy-per-millisecond
choice — that trade-off is exactly what Section 10.4 of the notebook quantifies.
</details>

<details>
<summary><b>Can I run this on CPU?</b></summary>

The notebook runs, but slowly: expect minutes per epoch instead of ~40 seconds, and the automatic mixed
precision is disabled without a GPU. The exported checkpoints also load CPU-only for the Gradio demo.
</details>

<details>
<summary><b>Are the results exactly reproducible?</b></summary>

The seed fixes data order, init and augmentation; some GPU kernels remain slightly non-deterministic, so
tiny run-to-run differences are normal. Checkpoints on Drive make resumed runs byte-identical to the
saved ones.
</details>

<details>
<summary><b>Why was the test set "touched only once"?</b></summary>

Any decision made on test data — architecture tweaks, hyper-parameters, best epoch — leaks information
and inflates the final number. All such decisions here use the validation split; the test set produces
the single final table in Section 9.
</details>

## Limitations

Stated plainly, from the notebook's own discussion:

- 20 of 101 classes; full-benchmark accuracy would be lower and rankings could shift.
- One training run per model — no multi-seed variance estimate; the ±1.0 pp interval covers only
  test-set sampling error.
- Hyper-parameters chosen sensibly, not exhaustively searched.
- Closed-set predictions: an unknown dish still receives a known label; the 40 % flag is a heuristic.
- Timings are specific to one Colab machine — the *ratios* between models are the meaningful part.
- Food-101 training images contain label noise, capping achievable accuracy.
- Robustness corruptions are synthetic proxies for real photo quality.

## Roadmap

- [ ] Train on all 101 classes (`NUM_CLASSES = 101`) and report full-benchmark Top-1/Top-5
- [ ] Repeat every run with multiple seeds; report mean ± standard deviation
- [ ] Ensemble M3 + M4 (probability averaging) and test-time augmentation
- [ ] Add an *unknown / not food* option or an out-of-distribution detector
- [ ] **Next stage of the assignment:** a hosted web front-end serving all four models from `metrics.json`
      with side-by-side predictions and measured accuracies
- [ ] Per-class Grad-CAM gallery in this README (as the models' own "food photography")

## Contributing

This is a course project, but improvements are welcome:

1. Open an issue describing the change (new model on the ladder? new corruption? 101-class run?).
2. Keep the fairness rules: any new model must train on the same splits and run the same evaluation cell.
3. Re-run the notebook end-to-end so every number stays code-generated — no hand-typed results.
4. Submit a pull request with the updated notebook and regenerated `summary_table.csv`.

## Team and Course

| Role | Name | ID |
|---|---|---|
| Student 1 | Sifat Ullah | 41230301581 |
| Student 2 | Moaz-Al-Mostahin | 41230301678 |
| Student 3 | Nahid Khan | 41230301680 |
| Student 4 | Md. Asif Mondol | 41230301709 |

| | |
|---|---|
| **Course** | CSE4385 |
| **Instructor** | Mohammad Nasif Sadique Khan |
| **Date** | 9 December, 2026 |

## References

1. L. Bossard, M. Guillaumin, L. Van Gool. *Food-101 — Mining Discriminative Food Components.* ECCV, 2014.
2. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR, 2016.
3. M. Tan, Q. Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML, 2019.
4. Z. Liu, Y. Lin, Y. Cao, H. Hu, et al. *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.* ICCV, 2021.
5. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna. *Rethinking the Inception Architecture* (label smoothing). CVPR, 2016.
6. L. N. Smith, N. Topin. *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates* (OneCycle). 2019.
7. R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV, 2017.

## License

Course project for CSE4385, shared for educational purposes. The Food-101 dataset is the work of
Bossard et al. (ETH Zürich) — please cite the paper above and respect the dataset's terms when using it.
Model weights and code: see the repository settings for the applicable license.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/divider.svg">
    <img src="assets/divider.svg" alt="decorative divider" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/foyzurasif59/AI_Food_Recognation">
    <b>foyzurasif59/AI_Food_Recognation</b>
  </a>
  · CSE4385 Deep Learning Course Project · built with PyTorch, timm and Gradio<br>
  <a href="#ai-food-recognition">back to top</a>
</p>
