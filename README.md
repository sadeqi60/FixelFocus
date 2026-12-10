<div align="center">

# Focus on Fixel

### *Client-Side Native-to-MNI Subcortical DBS Localization & Connectomics*

[![Live Web App](https://img.shields.io/badge/Launch_Live_Web_App-FA4616?style=for-the-badge&logo=googlechrome&logoColor=white)](https://sadeqi60.github.io/FixelFocus/)
[![FOCUS Atlas](https://img.shields.io/badge/FOCUS_Atlas-100_μm_7T_MNI-0021A5?style=for-the-badge)](https://doi.org/10.1016/j.neuron.2026.11.003)
[![Privacy](https://img.shields.io/badge/100%25_Client--Side-Zero_PHI_Upload-0d9488?style=for-the-badge)](#privacy--client-side-architecture)
[![marimo](https://img.shields.io/badge/marimo-anywidget-1e293b?style=for-the-badge)](focus_fixel_notebook.py)

[**Open Interactive Web App → https://sadeqi60.github.io/FixelFocus/**](https://sadeqi60.github.io/FixelFocus/)

*Built on the 100 μm FOCUS Human Subcortex Atlas (Friedrich et al., Neuron 2027) · Styled in University of Florida & Nature editorial design*

</div>

---

## Overview

**Focus on Fixel** is an interactive, zero-backend **WebGL 3D & 7T Ex Vivo MRI** web application and **marimo** notebook for **Deep Brain Stimulation (DBS) localization and connectomic fiber filtering**. It brings **164 high-resolution subcortical structures**, **154 manually curated connectome pathways**, a **translucent whole-brain shell**, and an **end-to-end client-side Native-to-MNI MRI/CT pipeline** directly into the browser—without uploading any patient data to an external server.

---

## End-to-End Client-Side Pipeline

```mermaid
flowchart LR
    A["Native Pre-op MRI\n(.nii / .nii.gz)"] --> C["6-DOF Rigid Co-Reg\n(NMI + Metal Masking)"]
    B["Native Post-op CT / MRI\n(.nii / .nii.gz)"] --> C
    C --> D["MRI → MNI152 Norm\n(12-DOF Subcortical /\nWebGPU SynthMorph)"]
    D --> E["Mini-WarpDrive QC\n(Local Gaussian Nudge)"]
    E --> F["CT / MRI Auto-Lead Fit\n(Weighted 3D PCA)"]
    F --> G["FOCUS 3D Engine\n164 Nuclei · 154 Tracts\nDirectional VTA & FX"]
    G --> H["Export\nSVG · PDF · JSON"]
```

---

## Key Features

| Module | Capabilities |
|---|---|
| **Subcortical Atlas** | **164** FOCUS structures (77 bilateral + 10 midline: STN, GPi/GPe, Forel's H/H1/H2, ZI, RN, SN, Nigrosomes 1–4, VLa/VLp, CM/Pf, etc.) + **translucent whole-brain shell** (`0.00–1.00` opacity). |
| **Connectomics** | **154** FOCUS connectome fiber bundles across 7 circuits (*Hyperdirect Cortico-STN*, *Pallidothalamic & Forel*, *Cerebellothalamic dDRTT*, *Indirect/Striato-Pallidal*, *CM/Pf*, *Cortico-IC*, *Limbic/Midbrain*) with live VTA fiber recruitment and dynamic neural signal propagation FX. |
| **Patient Pipeline** | Browser-native `.nii`/`.nii.gz` loader, **1-click Synthetic Demos (Post-op CT & Post-op MRI)**, **6-DOF CT/MRI→MRI rigid co-registration** (NMI + metal masking + subcortical brain-shift pass), **MRI→MNI152 normalization** (built-in 3-stage subcortical engine + optional **WebGPU ONNX SynthMorph**), **Mini-WarpDrive** local refinement, and **automatic 3D electrode fitting** for both **Post-op CT** (bright metal `> HU`) and **Post-op MRI** (dark susceptibility voids with Pre-op parenchymal subtraction). |
| **DBS Lead Models** | Accurate 3D geometry for **Boston Scientific Vercise Cartesia (1-3-3-1)**, **Abbott Infinity 6172 (1-3-3-1)**, **Medtronic SenSight B33005 (1-3-3-1)**, **Medtronic 3389**, and **Medtronic 3387**, with multi-contact/multi-segment directional steering, direct 3D contact clicking, and 3D lead dragging. |
| **7T Ex Vivo MRI Slicer** | Toggleable 3D orthogonal planes & 2D tri-planar viewer (`0.4 mm` subcortical crop) supporting **7T Template**, **Warped Patient MRI**, **Warped Post-op CT**, and **MRI + CT Blend**. |
| **Publication Exports** | **SVG** (clean atlas-only transparent 3D render + editable vector tract layers), **PDF** (UF-branded multi-page report with 3D & 7T MRI snapshots + quantitative tables), and **JSON** (full structured coordinates, overlaps & recruited pathways). |

---

## Quick Start

### 1. Use Online (Zero Installation)
Open **[https://sadeqi60.github.io/FixelFocus/](https://sadeqi60.github.io/FixelFocus/)** in Chrome, Edge, Safari, or Firefox:
1. Hover or click **Controls → Patient**.
2. Click **`Load Native DBS Demo Case (1-Click)`** → **`Run Full Pipeline`** (or drop in your own native `.nii`/`.nii.gz` Pre-op MRI and Post-op CT).
3. Inspect VTA anatomical overlaps (**Leads** tab), recruited pathways (**Tracts** tab), and export publication figures (**Export SVG / PDF / JSON**).

### 2. Run Locally as a `marimo` Notebook
Requires [uv](https://docs.astral.sh/uv/):
```bash
git clone https://github.com/sadeqi60/FixelFocus.git
cd FixelFocus
uv run marimo run focus_fixel_notebook.py
```

### 3. Built-in WebGPU SynthMorph v3 (Nonlinear Diffeomorphic Registration)
**Focus on Fixel** includes a pre-converted, folded **Harvard Martinos SynthMorph v3 FP16** ONNX model (`focus_fixel_app/models/synthmorph_fp16.onnx`, 50.7 MB, `λ = 0.5`). Select **`Built-in SynthMorph FP16 (WebGPU)`** under **Controls → Patient → Norm Engine** to run symmetric 3D nonlinear diffeomorphic registration directly in your browser's GPU (lazy-loaded once and cached in RAM). To rebuild from official `.h5` weights or customize smoothness `λ`:
```bash
uv run --with h5py --with numpy --with torch --with onnx \
  python tools/export_synthmorph_onnx.py --h5 synthmorph.deform.3.h5 --out focus_fixel_app/models/synthmorph_fp16.onnx --hyper 0.5
```

---

## Privacy & Client-Side Architecture

All NIfTI decompression, co-registration, normalization, CT artifact thresholding, and 3D WebGL rendering run **100% locally in your browser's memory**. No MRI/CT files or patient data are ever transmitted to a server.

---

## Repository Structure

```text
FixelFocus/
├── index.html                        # Instant-load GitHub Pages web app entry point
├── focus_fixel_notebook.py           # Standalone single-widget marimo notebook
├── focus_fixel_app/
│   ├── widget.py                     # FocusFixelWidget (anywidget)
│   ├── static/
│   │   ├── focus_fixel_widget.js     # Three.js WebGL engine, UI, FX & SVG/PDF/JSON export
│   │   ├── focus_fixel_widget.css    # UF Dark/Light frosted-glass & Nature typography
│   │   └── pipeline.js               # Client-side NIfTI, Co-reg, Norm, WarpDrive & CT PCA
│   └── cache/                        # Precomputed binary meshes, tracts, 7T MRI & 2mm MNI ref
├── tools/
│   └── export_synthmorph_onnx.py     # FP16 ONNX exporter for optional WebGPU SynthMorph
└── .github/workflows/deploy.yml      # Automated GitHub Pages deployment
```

---

## Citation & License

If you use **Focus on Fixel** or the underlying **FOCUS Atlas** in academic work, please cite:

> Friedrich, H., Sahin, I. A., Alho, E. J. L., Rajamani, N., Holanda, V. M., Oxenford, S., et al. (2027). **A precise atlas of the human subcortex**. *Neuron*, 115, 1–17. https://doi.org/10.1016/j.neuron.2026.11.003
>
> Hoffmann, M., Hoopes, A., Greve, D. N., Fischl, B., & Dalca, A. V. (2024). **Anatomy-aware and acquisition-agnostic joint registration with SynthMorph**. *Imaging Neuroscience*, 2, 1–33. https://doi.org/10.1162/imag_a_00197

```bibtex
@article{friedrich2027focus,
  title   = {A precise atlas of the human subcortex},
  author  = {Friedrich, Helen and Sahin, Ilkem Aysu and Alho, Eduardo J. L. and others and Edlow, Brian L. and Neudorfer, Clemens and Horn, Andreas},
  journal = {Neuron},
  volume  = {115},
  pages   = {1--17},
  year    = {2027},
  doi     = {10.1016/j.neuron.2026.11.003}
}
```

Atlas-derived data are distributed under the **MGB Open Access License 1.0** (non-commercial academic research use only; see [LICENSE.md](LICENSE.md)).

> **Disclaimer**: *Focus on Fixel is a research and educational visualization tool only. It is not a medical device and must not be used for clinical diagnosis, surgical targeting, or patient care.*
