<a id="top"></a>

# Web-Based SIBI Alphabet and BISINDO Vocabulary Translator Using MediaPipe Hands and Support Vector Machine

A 100% client-side Indonesian Sign Language translator web application running directly in standard web browsers using only a webcam—requiring **no backend server** and **no wearable sensors**. The system recognizes both the **SIBI alphabet (A–Z)** and **40 dynamic BISINDO vocabulary words** in real time, composes detected signs into Indonesian sentences, and converts the output into spoken Indonesian via the **Web Speech API (`id-ID`)** to support inclusive communication with the Deaf and Hard-of-Hearing community.

---

## Table of Contents

1. [Authors & Affiliation](#authors--affiliation)
2. [Research Background & Problem Statement](#research-background--problem-statement)
3. [Why Combine SIBI and BISINDO?](#why-combine-sibi-and-bisindo)
4. [Challenges in Combining SIBI & BISINDO (and Solutions)](#challenges-in-combining-sibi--bisindo-and-solutions)
5. [Key Features & System Architecture](#key-features--system-architecture)
6. [Repository Structure](#repository-structure)
7. [Methodology & Dataset](#methodology--dataset)
8. [Offline Model Evaluation Summary (v2.0)](#offline-model-evaluation-summary-v20)
9. [Running Locally](#running-locally)
10. [Citation](#citation)
11. [License](#license)

---

## Authors & Affiliation

**Institution**: Department of Informatics Engineering (*Program Studi Teknik Informatika*), **Nusa Putra University** (*Universitas Nusa Putra*), Sukabumi, Indonesia.

| Role | Name | Identifier / Affiliation |
| :--- | :--- | :--- |
| **Author & Developer** | **Muhamad Akbar Rizky Saputra** | NIM: `20230040236` — Department of Informatics Engineering, Nusa Putra University |
| **Research Supervisor** | **Somantri** | Department of Informatics Engineering, Nusa Putra University |

### Author Contributions (CRediT)
- **Muhamad Akbar Rizky Saputra**: Conceptualization, methodology, software development, data collection, data analysis, visualization, writing (original draft), and writing (review and editing).
- **Somantri**: Supervision, guidance, and validation.

---

## Research Background & Problem Statement

### Background
Deaf individuals continue to face a significant communication gap with the hearing public, who frequently do not understand sign language—limiting everyday social interaction and access to education. Indonesia utilizes two distinct sign language systems: **SIBI** (*Indonesian Sign Language System* / *Sistem Isyarat Bahasa Indonesia*), which follows the grammar of spoken Indonesian and is mainly used in formal schooling, and **BISINDO** (*Bahasa Isyarat Indonesia*), which grew organically within Indonesian Deaf communities and is used in daily life. Because these two systems differ in structure and usage, accessible assistive technology is needed both to bridge communication with Deaf individuals and to help the general public learn sign language.

Advances in computer vision have made sign recognition feasible through an ordinary webcam without additional hardware sensors such as **electromyography (EMG)**. While image-based deep learning methods such as **Convolutional Neural Networks (CNN)** and **You Only Look Once (YOLO)** are widely used for hand gesture recognition, their computational cost scales heavily with model size and hardware capabilities. A significantly lighter alternative is to extract **21 three-dimensional hand landmarks** using **MediaPipe Hands**—normalized relative to the wrist and normalized by scale for real-time stability—and feed them into classical machine learning models such as **Support Vector Machine (SVM)**, **Random Forest (RF)**, and **Multilayer Perceptron (MLP)**.

However, existing studies still face key practical limitations:
1. **Static-Only SIBI Coverage**: Many SIBI studies focus exclusively on static alphabet postures, whereas dynamic letters involving motion—specifically **J** and **Z**—require a dedicated temporal trajectory method.
2. **Fragmented BISINDO Approaches**: Prior BISINDO vocabulary studies typically rely on isolated gesture pipelines (either hand-shape classification or temporal motion tracking) without unifying them with alphabet fingerspelling.
3. **Server-Side Dependency**: Web-based sign translators that rely on server-side inference require a constant network connection, introduce round-trip latency, and raise video privacy concerns.

These limitations motivate a **100% client-side browser translator** that incorporates dedicated feature extraction for each sign language, landmark-velocity motion segmentation, frame-to-frame stabilization, and built-in speech synthesis.

### Research Objectives & Main Contribution
This study develops an online, client-side web translator that combines **SIBI alphabet** and **BISINDO vocabulary** recognition in a single browser application using **MediaPipe Hands** and **SVM** as the primary classifier, benchmarked against **RF** and **MLP**:
- **SIBI Component**: Recognizes all **26 letters**—24 static postures (`A–Y`, excluding `J` and `Z`) represented by **63 spatial features** derived from 21 3D landmarks, plus 2 dynamic letters (**J** and **Z**) tracked via temporal fingertip trajectories.
- **BISINDO Component**: Recognizes **40 dynamic vocabulary items** (14 two-handed and 26 one-handed signs), represented by **378 temporal features** spanning three motion phases (*initial*, *middle*, and *final*), supported by video sequence augmentation and landmark-velocity motion tracking.
- **Text-to-Speech & Inclusive Utility**: Assembles recognized signs into Indonesian sentences and converts them into spoken Indonesian via the **Web Speech API (`id-ID`)**, while offering built-in visual skeleton guides to assist hearing users in learning both SIBI and BISINDO.

The core contribution of this work is unifying SIBI alphabet recognition and BISINDO vocabulary recognition inside a single browser-native, client-side web application—with feature extraction, normalization, and temporal processing specifically adapted to the linguistic and kinematic characteristics of each sign language.

---

## Why Combine SIBI and BISINDO?

Because Indonesia uses two sign language systems with different contexts and structures, supporting both within a single assistive tool makes everyday communication and learning far more practical:

| Aspect | SIBI (*Indonesian Sign Language System*) | BISINDO (*Bahasa Isyarat Indonesia*) |
| :--- | :--- | :--- |
| **Origin & Context** | Follows spoken Indonesian grammar; primarily taught and used in formal schooling (*SLB*). | Grew organically within Indonesian Deaf communities; used naturally in daily life. |
| **Coverage in This System** | **26 alphabet letters (`A–Z`)**: 24 static one-handed signs + 2 dynamic signs (`J`, `Z`). | **40 dynamic vocabulary items**: 14 two-handed signs + 26 one-handed signs. |
| **Feature Representation** | **63 spatial features** (21 3D landmarks, wrist-relative & scale-normalized) + trajectory tracking for `J`/`Z`. | **378 temporal features** across 3 motion phases (*initial*, *middle*, *final*) + landmark-velocity segmentation. |
| **Complementary Role** | **Open-vocabulary fingerspelling** for proper nouns, personal names, addresses, and out-of-vocabulary terms. | **Natural conversational speed** for expressing everyday words and phrases directly. |

Combining SIBI and BISINDO bridges the gap between formal educational sign standards and daily Deaf community communication: users can express everyday phrases rapidly using BISINDO vocabulary (e.g., *"Halo, Saya ..."*) and spell any out-of-vocabulary word (such as a personal name) using SIBI letters within the same sentence buffer before speaking the complete sentence aloud.

---

## Challenges in Combining SIBI & BISINDO (and Solutions)

Integrating static/dynamic fingerspelling (SIBI) with dynamic 1- and 2-handed word trajectories (BISINDO) inside a real-time browser environment introduces several technical challenges:

1. **Spatial vs. Spatio-Temporal Feature Incompatibility**
   - *Challenge*: SIBI static letters depend on a single-frame, wrist-normalized 1-hand geometry (**63 features**), whereas BISINDO words are temporal gestures involving both handshape and 1-/2-hand trajectory evolution across time (**378 temporal features**: initial, middle, and final motion phases).
   - *Solution*: Separate, dedicated inference pipelines (`sibiEngine.js` and `bisindoEngine.js`) sharing a single MediaPipe Hands landmark stream.

2. **Dataset-to-Webcam Domain Shift (Waist-Rest vs. Chest-Level Framing)**
   - *Challenge*: Offline BISINDO dataset videos typically begin and end with the signer's hands resting at waist height, whereas live laptop webcam users start and hold signs in front of the chest. Feeding raw webcam frames directly into a video-trained classifier severely distorts temporal delta features.
   - *Solution*: The **Tri-Modal BISINDO Engine** combines (a) an **Int8-quantized Dual-MLP with a Waist-Rest Video Adapter** (`MOTION_MLP` + `POSE_SEQ_MLP`), (b) a **3-Phase Symmetrized Prototype Matcher** (`SYM_PROTOS_3PHASE`) invariant to left/right handedness, and (c) a **2-Phase Motion Lifecycle** that continuously records active motion (Phase 1 — Blue) and locks the word only after the hands hold steady at the end pose for `0.45 s` (Phase 2 — Green).

3. **Visually Similar Signs & Handedness Variation**
   - *Challenge*: Certain signs share highly overlapping 2D projections (e.g., SIBI *R/U*, *K/V*, *D/X/T*; BISINDO *Kamu* vs. *Dimana*, *Saya* vs. *Halo* vs. *Kemana*, and *Terima Kasih* vs. *Saya*), and users may sign with either their left or right hand.
   - *Solution*: Bilateral horizontal-flip scoring (`normal` vs. `flipped` orientation), symmetrized feature matching (`0.5 * (fNorm + fFlip)`), strict 1-hand vs. 2-hand class gating, and **3D Biomechanical & Kinematic Disambiguation** rules.

4. **Webcam Noise & False-Positive Face Detections**
   - *Challenge*: In close-range laptop webcams, MediaPipe Hands can occasionally misdetect facial contours (chin/cheeks/mouth) as a second hand—erroneously triggering two-handed BISINDO classes—or exhibit high-frequency landmark jitter.
   - *Solution*: MediaPipe confidence tuning (`minDetectionConfidence: 0.62`, `minTrackingConfidence: 0.58`), an **Anti-Face Geometric Filter** (bounding-box span, palm-length, and upper-center face-zone rejection), and **Adaptive Exponential Moving Average (EMA)** landmark stabilization.

5. **Simultaneous Mode Segmentation Ambiguity (Why Mode 3 — Hybrid Is Currently Locked)**
   - *Challenge*: Running 1-handed SIBI alphabet detection and 1-/2-handed dynamic BISINDO detection *simultaneously* creates inherent transition ambiguity: a single moving hand may represent a 1-handed BISINDO word (*Halo*, *Saya*, *Kamu*, *Dimana*, *Kemana*), a dynamic SIBI letter (*J*, *Z*), or simply the user moving their hand into position to hold a static SIBI letter.
   - *Solution*: To guarantee reliable real-time accuracy, **Mode 1 (SIBI Alphabet)** and **Mode 2 (BISINDO Vocabulary)** operate independently and can be toggled hands-free in `0.4 s` via the top-center camera touch zone (`Mode Alfabet SIBI` ↔ `Mode Gerak BISINDO`) while sharing one continuous sentence buffer. **Mode 3 (Hybrid)** is intentionally locked in the UI with an informational `(i)` indicator while automatic transition-gating is undergoing further refinement.

---

## Key Features & System Architecture

The application runs 100% client-side using **Tailwind CSS `3.4.17`**, **MediaPipe Hands `@mediapipe/hands@0.4.1675469240`**, native **ES Modules**, and the **Web Speech API (`id-ID`)**:

### 1. Mode 1 — SIBI Alphabet (A–Z, Single Hand)
- **24 Static Letters (`A–Y`, excluding `J` and `Z`)**: Normalizes 21 3D hand landmarks into a **63-dimensional spatial vector**, classified via an in-browser v2.0 float JSON ensemble (`sibi_model.json`: **70% multi-class RBF-SVC with Platt scaling** [`2,341` support vectors] + **30% MLP**) refined by anatomical rules.
- **2 Dynamic Letters (`J` and `Z`)**: Recognized via real-time fingertip trajectory tracking of the pinky (`J`) and index finger (`Z`).

### 2. Mode 2 — BISINDO Vocabulary (40 Dynamic Words)
- Covers **40 everyday Indonesian words** (14 two-handed and 26 one-handed signs), filterable across **4 structured 10-word packages** or all 40 words at once.
- Powered by the **Tri-Modal BISINDO Engine** (`bisindo_motion_model.json`, trained under a leakage-safe `video_id`-grouped split; **Int8 storage quantization applied specifically to MLP weight matrices** and dequantized to `Float32Array` on load, while scaler, biases, and 3-phase prototypes remain float) and **2-Phase Motion Lifecycle** (active motion capture → `0.45 s` end-pose stabilization → automatic word lock with auto-spacing).

### 3. Mode 3 — Hybrid Mode *(Under Refinement — Locked in UI)*
- Designed to merge simultaneous SIBI fingerspelling and BISINDO dynamic word detection; currently locked in the interface with a circular `(i)` status popover explaining that **Mode 1 (SIBI Alphabet)** and **Mode 2 (BISINDO Vocabulary)** are fully operational.

### 4. Hands-Free Interface & Learning Support
- **3 Hands-Free Camera Touch Zones (Top Bar, 0.4 s dwell)**:
  - **Top-Left (`Spasi`)**: Commit spelled SIBI word / insert space with snap audio cue.
  - **Top-Center (`Mode Alfabet SIBI` / `Mode Gerak BISINDO`)**: Switch between SIBI Alphabet and BISINDO Motion modes, synchronized with the toolbar and visual dictionary tabs.
  - **Top-Right (`Suara`)**: Read the assembled sentence aloud in Indonesian (`id-ID`).
- **Full 3-Column Workspace (6–4–2 Grid)**: Camera stage & live reference preview (6 cols) | Live confidence, sentence builder, timing sliders & TTS controls (4 cols) | Compact active vocabulary list (2 cols, always visible).
- **Interactive Visual Dictionary**: Tabbed canvas-rendered skeleton guides for all 26 SIBI letters and 40 BISINDO words with category and package filters.

---

## Repository Structure

```text
.
├── index.html                           # Clean semantic HTML layout + Tailwind & MediaPipe CDNs
├── assets/
│   ├── css/
│   │   └── style.css                    # Base typography & custom scrollbar styles
│   ├── data/
│   │   ├── guide_poses.json             # 26 SIBI A–Z visual hand pose guides
│   │   └── bisindo_word_guides.json     # 40 BISINDO vocabulary guides, packages & prototypes
│   ├── models/
│   │   ├── sibi_model.json              # v2.0 SIBI RBF-SVC (Platt scaling) + MLP float JSON
│   │   └── bisindo_motion_model.json    # v2.0 BISINDO Dual-MLP (Int8 weights) + float prototypes/scalers
│   └── js/
│       ├── config.js                    # Global constants, shortcut zones, runtime bindings & state
│       ├── modelLoader.js               # Parallel JSON loader, Int8 MLP dequantizer & file:// guard
│       ├── sibiEngine.js                # 63-feature normalization, Platt SVC + MLP ensemble & J/Z tracker
│       ├── bisindoEngine.js             # Tri-Modal BISINDO engine, 126/378-feature extraction & velocity
│       ├── cameraMediaPipe.js           # MediaPipe Hands, anti-face filter, Adaptive EMA, HUD & loop
│       ├── uiSpeech.js                  # 3-column UI sync, visual dictionary canvas, sentence & TTS
│       └── main.js                      # ES Module entry point & DOMContentLoaded wiring
├── training/
│   ├── manifests/
│   │   ├── sibi_split_manifest.csv
│   │   ├── sibi_group_manifest.csv
│   │   ├── bisindo_split_manifest.csv
│   │   ├── sibi_environment_specs.csv
│   │   └── bisindo_environment_specs.csv
│   ├── notebooks/
│   │   ├── 01_sibi_leakage_safe_experiment_v3.ipynb
│   │   └── 02_bisindo_leakage_safe_experiment_v3.ipynb
│   └── requirements.txt                 # Exact Python versions from *_environment_specs.csv
├── .gitignore
├── LICENSE
└── README.md
```

---

## Methodology & Dataset

### Research Design & Workflow
This study employs a **quantitative experimental approach** to evaluate classification algorithms objectively using numerical metrics under controlled test conditions. The web application was developed following the **Software Development Life Cycle (SDLC)** with an **iterative prototyping model**, continuously refining webcam-based recognition, temporal segmentation, and interface ergonomics until both detection and usability were stable.

The overall research pipeline proceeds from requirement analysis and dataset collection into two parallel feature-extraction pipelines, followed by stratified model benchmarking, Int8-quantized JSON export, and client-side web deployment:

<img width="384" height="747" alt="image" src="https://github.com/user-attachments/assets/ec490917-15da-447d-bad4-94cfeda63585" />

### Data Sources & Leakage-Safe Split Summary (v2.0)
Two public **Kaggle** datasets were utilized—one for static alphabet postures and one for dynamic vocabulary gestures—evaluated under a **leakage-safe experimental protocol** recorded in `training/manifests/`:
- **SIBI Alphabet Dataset** ([Kaggle: `alvinbintang/sibi-dataset`](https://www.kaggle.com/datasets/alvinbintang/sibi-dataset)): Static one-hand images across 24 letter classes, yielding **2,849 valid landmark samples** after MediaPipe Hands quality extraction (stratified 80:20 split: **2,279 training / 570 test**, plus near-duplicate group-aware validation `N_test = 548` tracked in `sibi_group_manifest.csv` and `sibi_split_manifest.csv`). Dynamic letters **J** and **Z** are recognized in real time via fingertip trajectory tracking.
- **BISINDO Vocabulary Dataset** ([Kaggle: `anggiyohanespardede/bisindo-40-kata-mp4`](https://www.kaggle.com/datasets/anggiyohanespardede/bisindo-40-kata-mp4)): **2,000 original motion videos** across 40 vocabulary classes (50 videos/class, 1–3 seconds each; 14 two-handed and 26 one-handed signs). To eliminate data leakage, splitting is performed strictly at the **`video_id` level before augmentation** (`bisindo_split_manifest.csv`, zero-overlap verified): **1,600 training videos** are augmented 4× into **6,400 training samples**, while **400 untouched original videos** (0 augmented copies) serve as the held-out test set.

| Dataset | Public Source | Type | Classes | Raw Data | Split Protocol | Training Set (80%) | Test Set (20%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **SIBI alphabet** | [Kaggle (`sibi-dataset`)](https://www.kaggle.com/datasets/alvinbintang/sibi-dataset) | Static image (one hand) | 24 static + 2 dynamic (`J`, `Z`) | Images (`2,849` valid landmarks) | Stratified & group-checked (`sibi_split_manifest.csv`, `sibi_group_manifest.csv`) | 2,279 samples | 570 samples |
| **BISINDO vocabulary** | [Kaggle (`bisindo-40-kata-mp4`)](https://www.kaggle.com/datasets/anggiyohanespardede/bisindo-40-kata-mp4) | Motion video (one and two hands) | 40 vocabulary items (14 two-handed, 26 one-handed) | 2,000 videos (50/class) | `video_id`-grouped pre-augmentation (`bisindo_split_manifest.csv`) | 1,600 videos → 6,400 samples (4× aug) | 400 untouched videos |

---

## Offline Model Evaluation Summary (v2.0)

Offline feature extraction, leakage-safe splitting, 5-fold cross-validation, ablation studies, McNemar paired significance tests, and quantization verification were executed in Google Colab (`training/notebooks/01_sibi_leakage_safe_experiment_v3.ipynb` and `02_bisindo_leakage_safe_experiment_v3.ipynb`).

### 1. SIBI Static Alphabet (24 Classes, 63 Spatial Features)
- **Protocol**: 5-Fold Stratified CV strictly on the 80% training set (`2,279` samples) and held-out evaluation on `N_test = 570` (`training/notebooks/01_sibi_leakage_safe_experiment_v3.ipynb`).
- **Deployed Web Artifact (`assets/models/sibi_model.json`, float JSON, non-Int8)**: Symmetric-trained **70:30 RBF-SVC (Platt scaling) + MLP** browser ensemble achieves **`94.39%` Test Accuracy** (`538/570`, 95% CI `[92.28%, 96.32%]`, Macro-F1 **`94.37%`**). Under the near-duplicate group-aware split (`N_test = 548`), standalone SVM (RBF) and MLP both achieve `94.34%`.

| Model | 5-Fold Stratified CV (Train) | Test Accuracy (`N = 570`) | 95% CI | Macro F1-Score | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF Kernel)** | 91.75% ± 1.16% | 92.81% (`529/570`) | `[90.70%, 94.91%]` | 92.86% | **2.00 s** |
| Random Forest | 91.00% ± 0.50% | 92.28% (`526/570`) | `[90.00%, 94.21%]` | 92.30% | 7.31 s |
| **MLP Neural Network** | **92.76% ± 1.12%** | **93.16%** (`531/570`) | `[91.05%, 95.09%]` | **93.25%** | 14.59 s |
| **Deployed Ensemble (70:30 SVC + MLP, Sym)** | — | **94.39%** (`538/570`) | `[92.28%, 96.32%]` | **94.37%** | — |

### 2. BISINDO Dynamic Vocabulary (40 Classes, 378 Temporal Features)
- **Protocol**: Leakage-safe `video_id`-grouped split (`1,600` train videos augmented 4× to `6,400` rows; `400` untouched test videos; zero `video_id` overlap) and 5-Fold Group-Aware CV strictly on the `1,600` training videos (`training/notebooks/02_bisindo_leakage_safe_experiment_v3.ipynb`). **36 out of 40 vocabulary classes** achieved a **100% F1-score** with RBF-SVM.
- **Deployed Web Artifact (`assets/models/bisindo_motion_model.json`)**: Uses **storage-only Int8 weight quantization** exclusively on the MLP weight matrices (`motion_mlp.w_b64` and `pose_mlp.w_b64` with per-column float scales `w_scales`), which `modelLoader.js` dequantizes to `Float32Array` upon loading; scalers (`mean`, `scale`), biases (`b`), and 3-phase symmetrized prototypes (`sym_protos`) remain float. Verified **100.00% Float32-vs-Int8 prediction parity** (`+0.00 pp` accuracy delta; single-MLP JSON compressed from `2,742.21 KB` to `452.12 KB`), with Full Tri-Modal fusion reaching **`98.75%`** (`395/400`) on untouched test videos.

| Model | 5-Fold Group-Aware CV | Test Accuracy (`N = 400` Videos) | 95% CI | Macro F1-Score | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF Kernel)** | **98.75% ± 0.48%** | **98.75%** (`395/400`) | `[97.50%, 99.75%]` | **98.75%** | 15.80 s |
| Random Forest | 98.12% ± 0.44% | 97.50% (`390/400`) | `[95.75%, 99.00%]` | 97.51% | 35.94 s |
| MLP Neural Network (FP32 / Int8) | 98.62% ± 0.15% | 97.75% (`391/400`) | `[96.00%, 99.00%]` | 97.75% | **9.26 s** |
| **Deployed Tri-Modal Fusion (Int8 Dual-MLP + 3-Phase Proto)** | — | **98.75%** (`395/400`) | `[97.50%, 99.75%]` | **98.75%** | — |

### Dataset & Reproducibility Notes
Raw video/image archives, intermediate caches, and large extracted CSVs (`*.zip`, `*.mp4`, `*.npz`, `*.csv`) are excluded via `.gitignore` (while keeping the split and environment manifests under `training/manifests/`). To reproduce offline experiments from scratch, download the original public datasets from Kaggle:
- **SIBI Alphabet Images**: https://www.kaggle.com/datasets/alvinbintang/sibi-dataset
- **BISINDO 40-Word Videos**: https://www.kaggle.com/datasets/anggiyohanespardede/bisindo-40-kata-mp4

The leakage-safe v3 notebooks are located in `training/notebooks/`, with exact split manifests and environment specs in `training/manifests/` and pinned dependencies in `training/requirements.txt`:

```bash
pip install -r training/requirements.txt
```

---

## Running Locally

Because the web application uses native **ES Modules** (`type="module"`) and `fetch()` to load model weights from `./assets/models/` and `./assets/data/`, **do not open `index.html` directly via `file://`**. Run a local HTTP server from the repository root:

```bash
python -m http.server 8000
```

Then open **http://localhost:8000** in your browser and allow webcam access.

---

## Citation

If you use this codebase, methodology, or model pipeline in academic work, please cite:

```bibtex
@misc{saputra2026sibi_bisindo_translator,
  author       = {Saputra, Muhamad Akbar Rizky and Somantri},
  title        = {Web-Based SIBI Alphabet and BISINDO Vocabulary Translator Using MediaPipe Hands and Support Vector Machine},
  year         = {2026},
  institution  = {Department of Informatics Engineering, Nusa Putra University},
  note         = {Student ID: 20230040236. Client-side Indonesian Sign Language Translator}
}
```

---

## License

This project is released under the [MIT License](./LICENSE).

---

<p align="right"><a href="#top">↑ Back to Top</a></p>
