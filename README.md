# FOCUS of Fixel

Interactive WebGL 3D & 7T Ex Vivo MRI subcortical **Deep Brain Stimulation (DBS) Localization & Connectomics** web application and **marimo** notebook built on the **100 μm FOCUS Human Subcortex Atlas**.

## Live Web App
Once GitHub Pages is enabled on this repository (**Settings → Pages → Source: GitHub Actions**), the app is live at:
`https://<your-github-username>.github.io/FixelFocus/`

## Features
- **164 Subcortical FOCUS Structures** + **Translucent Whole-Brain Shell** (0–1 opacity) in ICBM 2009b NLIN Asym (MNI) space.
- **154 FOCUS Connectome Fiber Bundles** with real-time VTA fiber-filtering and dynamic neural signal propagation FX.
- **Directional (1-3-3-1) & Ring DBS Leads**: Boston Scientific Vercise Cartesia, Abbott Infinity 6172, Medtronic SenSight B33005, Medtronic 3389 & 3387, with multi-contact/multi-segment selection, direct 3D contact clicking, and 3D lead dragging.
- **7T Ex Vivo MNI Tri-Planar MRI Slicer** (0.4 mm subcortical crop) with VTA contour overlays.
- **Publication-Grade Export**: One-click **PDF** (with embedded 3D WebGL & 7T MRI snapshots + localization/connectomics tables) and **JSON** report export.

## Run Locally with marimo
```bash
uv run marimo run focus_dbs_notebook.py
```

## Citation & License
Based on the **FOCUS Atlas**:
> Friedrich, H., Sahin, I. A., Alho, E. J. L., et al. (2027). *A precise atlas of the human subcortex*. **Neuron**, 115, 1–17. https://doi.org/10.1016/j.neuron.2026.11.003

Atlas-derived data are provided under the **MGB Open Access License 1.0** (non-commercial academic research use only; see [LICENSE.md](LICENSE.md)). Research tool only — not for clinical patient care.
