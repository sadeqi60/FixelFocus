"""Focus on Fixel — Client-Side Native-to-MNI DBS Localization & Connectomics AnyWidget."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anywidget
import traitlets

APP_DIR = Path(__file__).resolve().parent
CACHE_DIR = APP_DIR / "cache"
STATIC_DIR = APP_DIR / "static"

DEFAULT_LEADS: list[dict[str, Any]] = [
    {
        "id": "left",
        "label": "Left Lead",
        "enabled": True,
        "model": "Boston Vercise Cartesia (1-3-3-1)",
        "tip": [-12.2, -13.6, -8.2],
        "ringDeg": 62.0,
        "arcDeg": 16.0,
        "rotDeg": 0.0,
        "activeContacts": ["C1a", "C1b"],
        "amplitudeMa": 2.5,
        "vtaRadiusMm": 2.6,
        "color": "#FA4616",
    },
    {
        "id": "right",
        "label": "Right Lead",
        "enabled": True,
        "model": "Boston Vercise Cartesia (1-3-3-1)",
        "tip": [12.4, -13.4, -8.1],
        "ringDeg": 62.0,
        "arcDeg": -16.0,
        "rotDeg": 0.0,
        "activeContacts": ["C1a", "C1b"],
        "amplitudeMa": 2.5,
        "vtaRadiusMm": 2.6,
        "color": "#38bdf8",
    },
]


class FocusFixelWidget(anywidget.AnyWidget):
    """Full-screen UF-themed WebGL 3D & Client-Side Native-to-MNI DBS Pipeline Widget."""

    _esm = STATIC_DIR / "focus_fixel_widget.js"
    _css = STATIC_DIR / "focus_fixel_widget.css"

    meshes_bin = traitlets.Bytes(b"").tag(sync=True)
    tracts_bin = traitlets.Bytes(b"").tag(sync=True)
    mri_bin = traitlets.Bytes(b"").tag(sync=True)
    brain_bin = traitlets.Bytes(b"").tag(sync=True)
    mni_ref_bin = traitlets.Bytes(b"").tag(sync=True)

    meshes_meta = traitlets.Dict({}).tag(sync=True)
    tracts_meta = traitlets.Dict({}).tag(sync=True)
    mri_meta = traitlets.Dict({}).tag(sync=True)
    brain_meta = traitlets.Dict({}).tag(sync=True)
    mni_ref_meta = traitlets.Dict({}).tag(sync=True)

    leads = traitlets.List(DEFAULT_LEADS).tag(sync=True)
    selected_preset = traitlets.Unicode("PD — STN (Bilateral)").tag(sync=True)
    localization_summary = traitlets.Dict({}).tag(sync=True)

    def __init__(self, cache_dir: Path | str | None = None, **kwargs: Any) -> None:
        cdir = Path(cache_dir) if cache_dir else CACHE_DIR
        meshes_meta = json.loads((cdir / "atlas_meshes.json").read_text(encoding="utf-8"))
        tracts_meta = json.loads((cdir / "connectome_tracts.json").read_text(encoding="utf-8"))
        mri_meta = json.loads((cdir / "mri_subcortex.json").read_text(encoding="utf-8"))
        brain_meta = json.loads((cdir / "brain_shell.json").read_text(encoding="utf-8"))
        mni_ref_meta = json.loads((cdir / "mni_ref_2mm.json").read_text(encoding="utf-8"))

        super().__init__(
            meshes_meta=meshes_meta,
            tracts_meta=tracts_meta,
            mri_meta=mri_meta,
            brain_meta=brain_meta,
            mni_ref_meta=mni_ref_meta,
            meshes_bin=(cdir / "atlas_meshes.bin").read_bytes(),
            tracts_bin=(cdir / "connectome_tracts.bin").read_bytes(),
            mri_bin=(cdir / "mri_subcortex.bin").read_bytes(),
            brain_bin=(cdir / "brain_shell.bin").read_bytes(),
            mni_ref_bin=(cdir / "mni_ref_2mm.bin").read_bytes(),
            **kwargs,
        )
        self.on_msg(self._handle_frontend_msg)

    def _handle_frontend_msg(self, _widget: Any, content: dict[str, Any], _buffers: list[Any]) -> None:
        if not isinstance(content, dict) or content.get("type") != "state_update":
            return
        if "leads" in content:
            self.leads = content["leads"]
        if "selected_preset" in content:
            self.selected_preset = content["selected_preset"]
        if "localization_summary" in content:
            self.localization_summary = content["localization_summary"]
