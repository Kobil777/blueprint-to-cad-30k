# Blueprint-to-CAD 30K

[![Hugging Face Demo](https://img.shields.io/badge/Hugging_Face-Free_Demo_(100_Parts)-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/kob1991/blueprint-to-cad-30k-demo)
[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-4B5563?style=for-the-badge)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25537384.svg)](https://doi.org/10.5281/zenodo.25537384)

![Multi-View PBR Renders](preview_renders_16.png)

## Overview

**Blueprint-to-CAD 30K** is a synchronized multimodal engineering dataset combining:
- **3D B-Rep CAD solids (`.step`)**, **watertight meshes (`.stl`)**, **4,096-point clouds (`.npz`)**, and **B-Rep topological graphs** (`brep_graph.json`)
- **4-view 2D engineering blueprints** (clean PNG, vector SVG, realistic scanned JPG augmentation, and 2D vector primitives JSON)
- **6-view calibrated `1024×1024` lossless RGBA PBR renders** with OpenGL/OpenCV camera extrinsics (`≤ 1.3 px` max reprojection error)
- **Fact-checked Text-to-CAD prompts, VLM SFT (ChatML) dialogues, and DPO preference pairs**

All **30,000 parts** are 100% procedurally generated across **18 mechanical & electronic CAD generators** (`g01`–`g18`) and **6 balanced PBR materials**, with zero scraped third-party geometry.

This GitHub repository hosts the official Python streaming loader (`quick_loader.py`), schema verification CLI, and dataset documentation.

> **Instant Full-Scale Access (Polar.sh or Gumroad):**
> - **Indie & Research Tier (9,000 parts / 19.12 GB — $249):** [**Buy on Polar.sh**](https://buy.polar.sh/polar_cl_h8W1EJapnkWgzf6fwbdjQJgctmVF77e9S2oQG08WPhX) · [**Buy on Gumroad**](https://kobilzakirov.gumroad.com/l/blueprint-to-cad-9k-indie)
> - **Commercial Full Tier (30,000 parts / 63.53 GB — $890):** [**Buy on Polar.sh**](https://buy.polar.sh/polar_cl_zA2s5Nk13tBoSR1d7ARgqBzQ6tBJkL2hTz3mq1YUmci) · [**Buy on Gumroad**](https://kobilzakirov.gumroad.com/l/blueprint-to-cad-30k-commercial)

---

## Dataset Access & Tiers

| Metric | Free Demo (`01_demo_100`) | Indie & Research (`02_indie_9k`) | Commercial Full (`03_commercial_30k`) |
| :--- | :---: | :---: | :---: |
| **Parts** | 100 | 9,000 | 30,000 |
| **Generators (18 classes)** | 5–6 per class | Exact 500 per class | 1,666–1,667 per class |
| **Lossless 1024px RGBA Renders** | 600 (6/part) | 54,000 (6/part) | 180,000 (6/part) |
| **CAD & Blueprint Files** | 900 (9/part) | 81,000 (9/part) | 270,000 (9/part) |
| **Verified Specs (`specs_verified.jsonl`)** | 100 (100%) | 8,991 (99.90%) | 29,980 (99.93%) |
| **Text-to-CAD Prompts** | 100 | 8,991 | 29,980 |
| **VLM SFT ChatML Dialogues** | 500 (5/part) | 44,955 | 149,900 |
| **DPO Fact-Check Pairs** | 5 | 397 | 1,331 |
| **Canonical Split (`train / val / test`)** | `100 / 0 / 0` | `8,104 / 448 / 448` | `27,012 / 1,494 / 1,494` |
| **Watertight Manifold** | 98.00% | 97.48% | 97.48% |
| **Total Size** | 220 MB | 19.12 GB | 63.53 GB |
| **Access** | [HF](https://huggingface.co/datasets/kob1991/blueprint-to-cad-30k-demo) · [Zenodo](https://doi.org/10.5281/zenodo.25537384) | **$249** — [Polar.sh](https://buy.polar.sh/polar_cl_h8W1EJapnkWgzf6fwbdjQJgctmVF77e9S2oQG08WPhX) · [Gumroad](https://kobilzakirov.gumroad.com/l/blueprint-to-cad-9k-indie) | **$890** — [Polar.sh](https://buy.polar.sh/polar_cl_zA2s5Nk13tBoSR1d7ARgqBzQ6tBJkL2hTz3mq1YUmci) · [Gumroad](https://kobilzakirov.gumroad.com/l/blueprint-to-cad-30k-commercial) |

*Instant automated delivery: immediately after checkout on either Polar.sh or Gumroad, you receive `DOWNLOAD_INSTRUCTIONS.txt` (with a dedicated read-only Hugging Face access token and resumable download commands) and your corresponding `LICENSE.txt` file. Need a formal enterprise invoice or custom agreement? [Contact Sales](mailto:kobil_zak@list.ru?subject=Blueprint-to-CAD%2030K%20Enterprise%20License).*

---

## Visual Inspection

| Clean 4-View Blueprints | Scanned Blueprint Augmentation |
| :---: | :---: |
| ![Clean Blueprints](preview_first_16.png) | ![Scanned Blueprints](preview_first_16_scanned.png) |

---

## Supported Tasks

1. **Blueprint-to-CAD / Drawing-to-3D:** Reconstruct `.step` B-Rep solids, `.stl` meshes, or 4,096-point clouds from clean (`PNG`/`SVG`) or scanned (`JPG`) 4-view orthographic drawings and 2D vector primitives (`vectors_2d.json`).
2. **Multi-View 3D Reconstruction & Novel View Synthesis:** Train 3DGS, NeRF, or LRM models on 6 calibrated `1024×1024` lossless RGBA views (`iso_fl`, `iso_fr`, `iso_bl`, `iso_br`, `top_oblique`, `bottom_oblique`).
3. **Engineering VLM Fine-Tuning (SFT + DPO):** Ready-to-train ChatML dialogues (`vlm_sft_chatml.jsonl`) spanning 5 tasks per part (`blueprint_to_spec`, `blueprint_to_structured_json`, `blueprint_qa_1..3`) plus fact-checked DPO preference pairs (`specs_dpo_factcheck.jsonl`).
4. **Text-to-CAD & B-Rep Representation Learning:** Short and detailed engineering prompts (`text_to_cad_prompts.jsonl`) paired with `brep_graph.json` face/edge adjacency graphs and exact geometric ground truth.

---

## Quick Start

### 1. Clone this repository & install dependencies

```bash
git clone [https://github.com/Kobil777/blueprint-to-cad-30k.git](https://github.com/Kobil777/blueprint-to-cad-30k.git)
cd blueprint-to-cad-30k
pip install -r requirements.txt
```

### 2. Download the Free Demo (100 parts, 220 MB) from Hugging Face

```bash
hf download kob1991/blueprint-to-cad-30k-demo --repo-type dataset --local-dir ./blueprint_cad_demo_100
```

### 3. Verify integrity & stream paired samples (zero extraction)

```bash
python quick_loader.py ./blueprint_cad_demo_100 --verify-sha
```

```python
from pathlib import Path
from quick_loader import iter_paired_samples

for item in iter_paired_samples(Path("./blueprint_cad_demo_100"), split="train"):
    print(
        item["part_id"],
        item["source_generator"],
        item["material_preset"],
        len(item["views"]),
        len(item["cad_files"]),
    )
    break
```

---

## Zero-Leakage Guarantee & Quality Controls

- **Zero duplicates:** Every `source_sample_id` in the 30,000-part master dataset is unique (`0` duplicate geometries).
- **Leak-free scaling:** All 100 Demo parts come strictly from `split == "train"`. Upgrading `Demo` → `Indie 9K` → `Commercial 30K` preserves canonical `train / val / test` splits 1-to-1.
- **Rendering pipeline:** Blender 4.5.17 LTS Cycles OptiX, 32 spp with OIDN denoising, lossless VP8L RGBA WebP (`1024×1024`).
- **Automated checks:** 100% of archives and JSONL annotations passed 1:1 pairing validation, `EN-clean` text checks, and SHA-256 checksum verification (`SHA256SUMS.txt`).

---

## Licensing

- **Code in this repository (`quick_loader.py`, utilities):** Licensed under the [MIT License](LICENSE).
- **Dataset (`Demo 100`, `Indie 9K`, `Commercial 30K`):** Subject to separate dataset licenses. The Free Demo on Hugging Face and Zenodo is strictly for non-commercial evaluation and academic inspection. Commercial training or production use requires an **Indie 9K ($249)** ([Polar.sh](https://buy.polar.sh/polar_cl_h8W1EJapnkWgzf6fwbdjQJgctmVF77e9S2oQG08WPhX) · [Gumroad](https://kobilzakirov.gumroad.com/l/blueprint-to-cad-9k-indie)) or **Commercial 30K ($890)** ([Polar.sh](https://buy.polar.sh/polar_cl_zA2s5Nk13tBoSR1d7ARgqBzQ6tBJkL2hTz3mq1YUmci) · [Gumroad](https://kobilzakirov.gumroad.com/l/blueprint-to-cad-30k-commercial)) license.

For enterprise licensing, custom generators, or invoicing, contact **kobil_zak@list.ru**.

## Citation

```bibtex
@dataset{blueprint_to_cad_30k_2026,
  title     = {Blueprint-to-CAD 30K: A Multimodal Benchmark of 3D B-Rep CAD Models, Engineering Blueprints, Calibrated Multi-View Renders, and Verified VLM Annotations},
  author    = {Qobil Zokirov},
  year      = {2026},
  version   = {2.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25537384},
  url       = {[https://doi.org/10.5281/zenodo.25537384](https://doi.org/10.5281/zenodo.25537384)}
}
```
