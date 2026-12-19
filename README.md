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
8. [Offline Model Evaluation Summary](#offline-model-evaluation-summary)
9. [Citation](#citation)
10. [License](#license)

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
- **24 Static Letters (`A–Y`, excluding `J` and `Z`)**: Normalizes 21 3D hand landmarks into a **63-dimensional spatial vector**, classified via an in-browser ensemble (`sibi_model.json`: **70% RBF-SVM** with 240 support vectors + **30% MLP**) refined by anatomical rules.
- **2 Dynamic Letters (`J` and `Z`)**: Recognized via real-time fingertip trajectory tracking of the pinky (`J`) and index finger (`Z`).

### 2. Mode 2 — BISINDO Vocabulary (40 Dynamic Words)
- Covers **40 everyday Indonesian words** (14 two-handed and 26 one-handed signs), filterable across **4 structured 10-word packages** or all 40 words at once.
- Powered by the **Tri-Modal BISINDO Engine** (`bisindo_motion_model.json`) and **2-Phase Motion Lifecycle** (active motion capture → `0.45 s` end-pose stabilization → automatic word lock with auto-spacing).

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
│   │   ├── sibi_model.json              # SIBI RBF-SVM (240 SVs) + MLP ensemble weights
│   │   └── bisindo_motion_model.json    # Quantized Dual-MLP & 3-phase symmetrized prototypes
│   └── js/
│       ├── config.js                    # Global constants, shortcut zones, runtime bindings & state
│       ├── modelLoader.js               # Parallel JSON loader, Int8 MLP unpacker & file:// guard
│       ├── sibiEngine.js                # 63-feature normalization, SIBI ensemble & dynamic J/Z tracker
│       ├── bisindoEngine.js             # Tri-Modal BISINDO engine, 126/378-feature extraction & velocity
│       ├── cameraMediaPipe.js           # MediaPipe Hands, anti-face filter, Adaptive EMA, HUD & loop
│       ├── uiSpeech.js                  # 3-column UI sync, visual dictionary canvas, sentence & TTS
│       └── main.js                      # ES Module entry point & DOMContentLoaded wiring
├── training/
│   ├── notebooks/
│   │   ├── Training_SIBI_SCP_Riset_2.ipynb
│   │   └── Training_Data_Gerakan_BISINDO_Riset_SCP_2.ipynb
│   └── requirements.txt                 # Exact Python dependencies used in Colab training
├── .gitignore
├── LICENSE
└── README.md
```

---

## Methodology & Dataset

### Research Design & Workflow
This study employs a **quantitative experimental approach** to evaluate classification algorithms objectively using numerical metrics under controlled test conditions. The web application was developed following the **Software Development Life Cycle (SDLC)** with an **iterative prototyping model**, continuously refining webcam-based recognition, temporal segmentation, and interface ergonomics until both detection and usability were stable.

The overall research pipeline proceeds from requirement analysis and dataset collection into two parallel feature-extraction pipelines, followed by stratified model benchmarking, Int8-quantized JSON export, and client-side web deployment:

```mermaid
flowchart TD
    A["Requirement Analysis & Kaggle Data Collection"] --> B["SIBI Pipeline: Static Images (63 Spatial Features)"]
    A --> C["BISINDO Pipeline: Motion Videos (4x Augmentation, 378 3-Phase Temporal Features)"]
    B --> D["Stratified 80:20 Split & 5-Fold Cross-Validation"]
    C --> D
    D --> E["Training & Comparison: SVM (RBF) vs. RF vs. MLP"]
    E --> F["Evaluation: Confusion Matrices, Accuracy & Macro F1-Score"]
    F --> G["Export Weights to Int8-Quantized JSON"]
    G --> H["Client-Side Web App (MediaPipe Hands + Text + Web Speech API id-ID)"]
```

### Data Sources & Split Summary
Two public **Kaggle** datasets were utilized—one for static alphabet postures and one for dynamic vocabulary gestures:
- **SIBI Alphabet Dataset** ([Kaggle: `alvinbintang/sibi-dataset`](https://www.kaggle.com/datasets/alvinbintang/sibi-dataset)): Static one-hand images across 24 letter classes, yielding **754 valid landmark samples** after MediaPipe Hands quality extraction (603 training / 151 test). The two directional dynamic letters (**J** and **Z**) are recognized in real time via temporal fingertip trajectory tracking.
- **BISINDO Vocabulary Dataset** ([Kaggle: `anggiyohanespardede/bisindo-40-kata-mp4`](https://www.kaggle.com/datasets/anggiyohanespardede/bisindo-40-kata-mp4)): **2,000 original motion videos** across 40 vocabulary classes (50 videos/class, 1–3 seconds each; 14 two-handed and 26 one-handed signs), expanded 4× through sequence augmentation into **8,000 samples** (6,400 training / 1,600 test). For structured interface testing and guided learning, the 40 words are organized into **four focus packages of 10 words each**.

| Dataset | Public Source | Type | Classes | Raw Data | Total Final Samples | Training Data (80%) | Test Data (20%) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **SIBI alphabet** | [Kaggle (`sibi-dataset`)](https://www.kaggle.com/datasets/alvinbintang/sibi-dataset) | Static image (one hand) | 24 static + 2 dynamic (`J`, `Z`) | Images | 754 samples | 603 samples | 151 samples |
| **BISINDO vocabulary** | [Kaggle (`bisindo-40-kata-mp4`)](https://www.kaggle.com/datasets/anggiyohanespardede/bisindo-40-kata-mp4) | Motion video (one and two hands) | 40 vocabulary items (14 two-handed, 26 one-handed) | 2,000 videos (50/class) | 8,000 samples (4× augmented) | 6,400 samples | 1,600 samples |

---

## Offline Model Evaluation Summary

Offline feature extraction, augmentation, and stratified benchmarking were conducted in Google Colab comparing **Support Vector Machine (RBF Kernel)**, **Random Forest (RF)**, and **Multilayer Perceptron (MLP)** using confusion matrices, Accuracy, Macro Precision, Macro Recall, and Macro F1-Score.

### 1. SIBI Static Alphabet (24 Classes, 63 Spatial Features)
- **Dataset**: 754 valid samples extracted via MediaPipe Hands from `Citra_SIBI.zip` (24 static letters `A–Y`, excluding dynamic `J` and `Z`), evaluated using a stratified **80:20 train/test split** (603 training / 151 test samples) and **5-Fold Stratified Cross-Validation** (`training/notebooks/Training_SIBI_SCP_Riset_2.ipynb`).

| Model | 5-Fold Stratified CV | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF Kernel)** | **93.03% ± 2.41%** | **97.35%** | **97.38%** | **97.08%** | **96.96%** | **0.56 s** |
| Random Forest | 87.39% ± 2.98% | 90.07% | 90.36% | 89.10% | 88.73% | 11.01 s |
| MLP Neural Network | 72.31% ± 6.75% | 89.40% | 88.71% | 87.14% | 87.18% | 1.56 s |

### 2. BISINDO Dynamic Vocabulary (40 Classes, 378 Temporal Features)
- **Dataset & Augmentation**: 2,000 original videos from `BISINDO_video.zip` (50 videos/word across 14 two-handed and 26 one-handed signs; mean duration `2.42 s`, mean `72.60 frames/video`) augmented **4×** (full original, 10%-trimmed fast original, full horizontal flip, fast horizontal flip) into **8,000 samples**, represented as **378 temporal features** (initial, middle, and final motion phases) with Z-score standardization (`training/notebooks/Training_Data_Gerakan_BISINDO_Riset_SCP_2.ipynb`).
- **Split**: Stratified **80:20** split (6,400 training / 1,600 test samples). **33 out of 40 vocabulary classes** achieved a **100% F1-score** with RBF-SVM.

| Model | 5-Fold Stratified CV | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF Kernel)** | **99.20% ± 0.28%** | **99.25%** | **99.26%** | **99.25%** | **99.25%** | 69.90 s |
| Random Forest | 98.88% ± 0.38% | 99.12% | 99.14% | 99.13% | 99.12% | 154.18 s |
| MLP Neural Network | 98.89% ± 0.33% | 98.94% | 99.05% | 98.94% | 98.93% | **27.93 s** |

### Dataset & Reproducibility Notes
Raw video/image archives and large extracted CSVs (`*.zip`, `*.mp4`, `*.csv`) are intentionally excluded from this repository via `.gitignore` to keep the repository lightweight. To reproduce offline training from scratch, download the original public datasets directly from Kaggle:
- **SIBI Alphabet Images**: https://www.kaggle.com/datasets/alvinbintang/sibi-dataset
- **BISINDO 40-Word Videos**: https://www.kaggle.com/datasets/anggiyohanespardede/bisindo-40-kata-mp4

The full Google Colab training notebooks are included in `training/notebooks/` and use the exact dependencies listed in `training/requirements.txt`:

```bash
pip install -r training/requirements.txt
```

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
