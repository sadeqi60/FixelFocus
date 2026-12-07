# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "nibabel>=5.0",
#     "numpy>=1.26",
#     "scipy>=1.11",
#     "scikit-image>=0.22",
#     "h5py>=3.10",
# ]
# ///
"""Precompute ultra-fast binary cache for the FOCUS Atlas DBS Localization & Connectomics Widget.

Outputs into focus_dbs_app/cache/:
  - atlas_meshes.json + atlas_meshes.bin     (164 3D anatomical surfaces + interior sample points)
  - connectome_tracts.json + connectome_tracts.bin (154 bilateral white matter fiber bundles)
  - mri_subcortex.json + mri_subcortex.bin   (0.4 mm subcortical crop of the 100 um 7T MNI template)
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import scipy.io as sio
from scipy.ndimage import binary_fill_holes, gaussian_filter
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parent.parent
ATLAS_DIR = ROOT / "FOCUS Atlas (Friedrich 2026)"
CONN_DIR = ROOT / "FOCUS Atlas Connectome (Friedrich 2026)"
TEMPLATE_PATH = ROOT / "Refined 7T MNI template" / "7T_100um_Edlow_2019_Friedrich_2026_refine.nii.gz"
CACHE_DIR = Path(__file__).resolve().parent / "cache"

# Curated anatomical metadata: (full_name, zone, hex_color, default_visible)
STRUCTURE_META: dict[str, tuple[str, str, str, bool]] = {
    # Subthalamus (core DBS targets)
    "STN": ("Subthalamic Nucleus", "Subthalamus", "#ff6b35", True),
    "ZI": ("Zona Incerta", "Subthalamus", "#f7b801", True),
    "h": ("Field of Forel H", "Subthalamus", "#00d4aa", True),
    "h1": ("Field of Forel H1 (Thalamic Fasciculus)", "Subthalamus", "#00f5d4", True),
    "h2": ("Field of Forel H2 (Lenticular Fasciculus)", "Subthalamus", "#00bbf9", True),
    # Basal Ganglia
    "GPi": ("Globus Pallidus Internus", "Basal Ganglia", "#3a86ff", True),
    "GPe": ("Globus Pallidus Externus", "Basal Ganglia", "#8338ec", True),
    "VP": ("Ventral Pallidum", "Basal Ganglia", "#a855f7", False),
    "ST": ("Striatum (Caudate & Putamen)", "Basal Ganglia", "#64748b", False),
    "Nac": ("Nucleus Accumbens", "Basal Ganglia", "#ec4899", False),
    "Si": ("Substantia Innominata", "Basal Ganglia", "#d946ef", False),
    "BM": ("Basal Nucleus of Meynert", "Basal Ganglia", "#f472b6", False),
    "HIP": ("Hippocampus", "Basal Ganglia", "#84cc16", False),
    "OT": ("Olfactory Tubercle", "Basal Ganglia", "#a3e635", False),
    # Midbrain
    "RN": ("Red Nucleus", "Midbrain", "#ef4444", True),
    "RNc": ("Capsule of the Red Nucleus", "Midbrain", "#fca5a5", False),
    "SN": ("Substantia Nigra", "Midbrain", "#6366f1", True),
    "N1": ("Nigrosome 1", "Midbrain", "#c084fc", False),
    "N2": ("Nigrosome 2", "Midbrain", "#a78bfa", False),
    "N3": ("Nigrosome 3", "Midbrain", "#818cf8", False),
    "N4": ("Nigrosome 4", "Midbrain", "#60a5fa", False),
    "Pbn": ("Parabrachial Pigmented Nucleus (VTA)", "Midbrain", "#fb923c", False),
    "PNn": ("Paranigral Nucleus (VTA)", "Midbrain", "#fdba74", False),
    "CLin": ("Caudal Linear Nucleus (VTA)", "Midbrain", "#fed7aa", False),
    "IPn": ("Interpeduncular Nucleus", "Midbrain", "#f97316", False),
    "PAG": ("Periaqueductal Gray", "Midbrain", "#94a3b8", False),
    "Rimlf": ("Rostral Interstitial Nucleus of MLF", "Midbrain", "#f43f5e", False),
    "IIIN": ("Oculomotor Nucleus (III)", "Midbrain", "#fb7185", False),
    "IVN": ("Trochlear Nucleus (IV)", "Midbrain", "#fda4af", False),
    "EW": ("Edinger-Westphal Nucleus", "Midbrain", "#e11d48", False),
    "SC": ("Superior Colliculus", "Midbrain", "#78716c", False),
    "IC": ("Inferior Colliculus", "Midbrain", "#a8a29e", False),
    # Thalamus & Epithalamus
    "Th": ("Thalamus (Whole)", "Thalamus", "#38bdf8", False),
    "VLa": ("Ventral Lateral Anterior Nucleus", "Thalamus", "#22d3ee", True),
    "VLP": ("Ventral Lateral Posterior Nucleus (Vim)", "Thalamus", "#06b6d4", True),
    "Va": ("Ventral Anterior Nucleus", "Thalamus", "#67e8f9", False),
    "VM": ("Ventral Medial Nucleus", "Thalamus", "#0ea5e9", False),
    "VPL": ("Ventral Posterior Lateral Nucleus", "Thalamus", "#0284c7", False),
    "VPM": ("Ventral Posterior Medial Nucleus", "Thalamus", "#0369a1", False),
    "VPI": ("Ventral Posterior Inferior Nucleus", "Thalamus", "#075985", False),
    "CM": ("Centromedian Nucleus", "Thalamus", "#10b981", True),
    "Pf": ("Parafascicular Nucleus", "Thalamus", "#34d399", True),
    "Spf": ("Subparafascicular Nucleus", "Thalamus", "#6ee7b7", False),
    "CL": ("Central Lateral Nucleus", "Thalamus", "#059669", False),
    "CeM": ("Central Medial Nucleus", "Thalamus", "#047857", False),
    "mdmc": ("Mediodorsal Nucleus (Magnocellular)", "Thalamus", "#14b8a6", False),
    "mdpc": ("Mediodorsal Nucleus (Parvocellular)", "Thalamus", "#2dd4bf", False),
    "Rt": ("Reticular Thalamic Nucleus", "Thalamus", "#99f6e4", False),
    "AV": ("Anteroventral Nucleus", "Thalamus", "#0d9488", False),
    "AM": ("Anteromedial Nucleus", "Thalamus", "#115e59", False),
    "AD": ("Anterodorsal Nucleus", "Thalamus", "#134e4a", False),
    "Ld": ("Lateral Dorsal Nucleus", "Thalamus", "#5eead4", False),
    "Lp": ("Lateral Posterior Nucleus", "Thalamus", "#22c55e", False),
    "Po": ("Posterior Thalamic Nucleus", "Thalamus", "#4ade80", False),
    "Li": ("Limitans Nucleus", "Thalamus", "#86efac", False),
    "PuA": ("Anterior Pulvinar", "Thalamus", "#16a34a", False),
    "PuI": ("Inferior Pulvinar", "Thalamus", "#15803d", False),
    "PuMPuL": ("Medial & Lateral Pulvinar", "Thalamus", "#166534", False),
    "LGN": ("Lateral Geniculate Nucleus", "Thalamus", "#65a30d", False),
    "MGN": ("Medial Geniculate Nucleus", "Thalamus", "#84cc16", False),
    "Hb": ("Habenula", "Thalamus", "#eab308", False),
    "Hbl": ("Lateral Habenular Nucleus", "Thalamus", "#facc15", False),
    "Hbm": ("Medial Habenular Nucleus", "Thalamus", "#fde047", False),
    "Pin": ("Pineal Body", "Thalamus", "#fef08a", False),
    "MB": ("Mammillary Body", "Thalamus", "#f59e0b", False),
    "NTL": ("Lateral Tuberal Nucleus", "Thalamus", "#d97706", False),
    # Cerebellum
    "DN": ("Dentate Nucleus", "Cerebellum", "#fb7185", False),
    "FN": ("Fastigial Nucleus", "Cerebellum", "#f43f5e", False),
    "InPn": ("Interposed Nucleus", "Cerebellum", "#e11d48", False),
    # White Matter Segmentations
    "al": ("Ansa Lenticularis", "White Matter", "#c084fc", False),
    "fct": ("Fasciculus Thalamicus", "White Matter", "#a855f7", False),
    "palhy": ("Pallidohypothalamic Tract", "White Matter", "#e879f9", False),
    "mmt": ("Mammillothalamic Tract", "White Matter", "#f59e0b", True),
    "prf": ("Principal Fasciculus", "White Matter", "#fbbf24", False),
    "fr": ("Fasciculus Retroflexus", "White Matter", "#f472b6", False),
    "CNIII": ("Oculomotor Nerve", "White Matter", "#fb7185", False),
    "mlf": ("Medial Longitudinal Fasciculus", "White Matter", "#60a5fa", False),
    "ml": ("Medial Lemniscus", "White Matter", "#38bdf8", False),
    "lml": ("Lateral Medullary Lamina", "White Matter", "#cbd5e1", False),
    "mml": ("Medial Medullary Lamina", "White Matter", "#94a3b8", False),
    "icml": ("Incomplete Medullary Lamina", "White Matter", "#64748b", False),
    "supml": ("Supplementary Medullary Lamina", "White Matter", "#475569", False),
    "ac": ("Anterior Commissure", "White Matter", "#e2e8f0", True),
    "fx": ("Fornix", "White Matter", "#fde047", False),
    "Hbc": ("Habenular Commissure", "White Matter", "#fef08a", False),
    "onxt": ("Optic Nerve, Chiasm & Tract", "White Matter", "#a3e635", False),
    "pcSCc": ("Posterior & Superior Colliculus Commissure", "White Matter", "#cbd5e1", False),
}


def classify_tract(base_name: str) -> tuple[str, str, str]:
    """Return (pretty_name, circuit_group, hex_color) for a FOCUS tract base name."""
    b = base_name
    if b.endswith("_stn") and b.startswith("BA"):
        return (f"Hyperdirect {b.replace('_stn', '')} -> STN", "Hyperdirect (Cortico-STN)", "#ff595e")
    if b.endswith("_ic") and b.startswith("BA"):
        return (f"Cortico-IC {b.replace('_ic', '')}", "Cortico-Internal Capsule", "#ff924c")
    if b.endswith("_vpl") or b.endswith("_vpm"):
        return (f"Thalamocortical {b.replace('_', ' -> ').upper()}", "Thalamocortical Sensory", "#ffca3a")
    if b.startswith(("al_to_", "fl_to_", "palhy", "as")):
        pretty = {
            "al_to_va": "Ansa Lenticularis -> VA",
            "al_to_cmpf": "Ansa Lenticularis -> CM/Pf",
            "fl_to_va": "Fasciculus Lenticularis -> VA",
            "fl_to_cmpf": "Fasciculus Lenticularis -> CM/Pf",
            "palhy": "Pallidohypothalamic Tract",
            "as": "Ansa Subthalamica",
        }.get(b, b)
        return (pretty, "Pallidothalamic & Forel", "#00f5d4")
    if b.startswith("dDRTT"):
        return (f"Dentato-Rubro-Thalamic ({b.replace('dDRTT_', '')})", "Cerebellothalamic (dDRTT)", "#00bbf9")
    if b.startswith(("gpe_stn", "gpi_stn", "gpi_md", "gpi_to_ppn", "stn_to_", "cd_to_", "put_to_", "snr_to_", "venStr_to_")):
        return (b.replace("_", " "), "Basal Ganglia & Indirect", "#8338ec")
    if b.startswith(("cm_to_", "pf_to_")):
        return (b.replace("_", " "), "Intralaminar (CM/Pf)", "#10b981")
    return (b.replace("_", " "), "Limbic, Midbrain & Cranial", "#f472b6")


def laplacian_smooth(verts: np.ndarray, faces: np.ndarray, iterations: int = 2, lam: float = 0.35) -> np.ndarray:
    """Fast vectorized Laplacian mesh smoothing."""
    v = verts.copy()
    n = len(v)
    if n == 0 or len(faces) == 0:
        return v
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(src, minlength=n).astype(np.float32)
    deg[deg == 0] = 1.0
    for _ in range(iterations):
        acc = np.zeros_like(v)
        np.add.at(acc, src, v[dst])
        avg = acc / deg[:, None]
        v = v + lam * (avg - v)
    return v


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute unit per-vertex normals."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norm = np.linalg.norm(vn, axis=1, keepdims=True)
    norm[norm < 1e-8] = 1.0
    return (vn / norm).astype(np.float32)


def stream_nii_gz_crop(
    fpath: Path,
    lo: tuple[int, int, int],
    hi: tuple[int, int, int],
    step: int,
    dtype: np.dtype,
    shape: tuple[int, int, int],
    vox_offset: int,
) -> np.ndarray:
    """Stream a sub-volume from a large .nii.gz in <20 MB RAM (NIfTI is Fortran-ordered: Z slowest)."""
    nx, ny, nz = shape
    itemsize = dtype.itemsize
    slice_bytes = nx * ny * itemsize
    z_indices = list(range(lo[2], hi[2], step))
    out_x = len(range(lo[0], hi[0], step))
    out_y = len(range(lo[1], hi[1], step))
    out = np.empty((out_x, out_y, len(z_indices)), dtype=dtype)

    with gzip.open(fpath, "rb") as f:
        # Skip header + leading Z slices before lo[2]
        skip_bytes = vox_offset + lo[2] * slice_bytes
        remaining = skip_bytes
        while remaining > 0:
            chunk = f.read(min(remaining, 16 * 1024 * 1024))
            if not chunk:
                break
            remaining -= len(chunk)

        cur_z = lo[2]
        for out_k, target_z in enumerate(z_indices):
            while cur_z < target_z:
                f.read(slice_bytes)
                cur_z += 1
            raw = f.read(slice_bytes)
            arr2d = np.frombuffer(raw, dtype=dtype).reshape((nx, ny), order="F")
            out[:, :, out_k] = arr2d[lo[0] : hi[0] : step, lo[1] : hi[1] : step]
            cur_z += 1
    return out


def build_meshes() -> None:
    t0 = time.time()
    meta_list = []
    bin_chunks: list[bytes] = []
    byte_offset = 0
    rng = np.random.default_rng(42)

    total_tris = 0
    for hemi in ("lh", "rh", "midline"):
        hdir = ATLAS_DIR / hemi
        nii_files = sorted(hdir.glob("*.nii.gz"))
        for fpath in nii_files:
            code = fpath.name[:-7]
            img = nib.load(str(fpath))
            aff = img.affine
            shape = img.shape

            # Handle uncropped full-template masks (e.g. ml.nii.gz at 1971x2331x1891) via low-RAM streaming
            if int(np.prod(shape)) > 80_000_000:
                inv_aff = np.linalg.inv(aff)
                rmin = np.array([-32.0, -48.0, -45.0, 1.0])
                rmax = np.array([32.0, 5.0, 12.0, 1.0])
                i0 = np.floor((inv_aff @ rmin)[:3]).astype(int)
                i1 = np.ceil((inv_aff @ rmax)[:3]).astype(int)
                lo = tuple(int(x) for x in np.maximum(0, np.minimum(i0, i1)))
                hi = tuple(int(x) for x in np.minimum(np.array(shape), np.maximum(i0, i1)))
                step = 4
                sub_raw = stream_nii_gz_crop(
                    fpath, lo, hi, step, img.get_data_dtype(), shape, int(img.dataobj._offset)
                )
                sub = sub_raw > 0
                if not sub.any():
                    continue
                nvox = int(sub.sum()) * (step ** 3)
                # Shift affine to cropped origin
                aff = aff.copy()
                aff[:3, 3] = (img.affine @ np.array([lo[0], lo[1], lo[2], 1.0]))[:3]
            else:
                data = np.asarray(img.dataobj)
                mask = data > 0
                nvox = int(mask.sum())
                if nvox == 0:
                    continue
                max_dim = max(mask.shape)
                if max_dim > 300:
                    step = 7
                elif max_dim > 180:
                    step = 5
                elif max_dim > 110:
                    step = 4
                elif max_dim > 60:
                    step = 3
                elif max_dim > 30:
                    step = 2
                else:
                    step = 1
                sub = mask[::step, ::step, ::step]
                if not sub.any():
                    sub = mask
                    step = 1

            voxel_vol_mm3 = float(abs(np.linalg.det(aff[:3, :3])))
            vol_mm3 = round(nvox * voxel_vol_mm3, 3)

            # Fast centroid, bbox, and interior sample points from decimated mask
            ijk_sub = np.argwhere(sub) * step
            xyz_sub = (ijk_sub @ aff[:3, :3].T) + aff[:3, 3]
            centroid = [round(float(x), 2) for x in xyz_sub.mean(axis=0)]
            bmin = [round(float(x), 2) for x in xyz_sub.min(axis=0)]
            bmax = [round(float(x), 2) for x in xyz_sub.max(axis=0)]

            n_pts = min(240, len(xyz_sub))
            if len(xyz_sub) > n_pts:
                sel = rng.integers(0, len(xyz_sub), size=n_pts)
                pts = xyz_sub[sel].astype(np.float32)
            else:
                pts = xyz_sub.astype(np.float32)

            sub_pad = np.pad(sub.astype(np.float32), 1, mode="constant", constant_values=0.0)

            verts_vox, faces, _, _ = marching_cubes(sub_pad, level=0.5)
            verts_vox = (verts_vox - 1.0) * step
            verts = ((verts_vox @ aff[:3, :3].T) + aff[:3, 3]).astype(np.float32)
            faces = faces.astype(np.uint32)

            verts = laplacian_smooth(verts, faces, iterations=2, lam=0.35).astype(np.float32)
            normals = compute_vertex_normals(verts, faces)

            v_bytes = verts.tobytes()
            n_bytes = normals.tobytes()
            f_bytes = faces.tobytes()
            p_bytes = pts.tobytes()

            v_off = byte_offset
            byte_offset += len(v_bytes)
            n_off = byte_offset
            byte_offset += len(n_bytes)
            f_off = byte_offset
            byte_offset += len(f_bytes)
            p_off = byte_offset
            byte_offset += len(p_bytes)

            bin_chunks.extend([v_bytes, n_bytes, f_bytes, p_bytes])
            total_tris += len(faces)

            full_name, zone, color, def_vis = STRUCTURE_META.get(
                code, (code, "Other", "#94a3b8", False)
            )
            uid = f"{hemi}_{code}"
            meta_list.append(
                {
                    "id": uid,
                    "code": code,
                    "name": full_name,
                    "hemi": hemi,
                    "zone": zone,
                    "color": color,
                    "defaultVisible": def_vis,
                    "volumeMm3": vol_mm3,
                    "centroid": centroid,
                    "bbox": [bmin, bmax],
                    "nVerts": int(len(verts)),
                    "nFaces": int(len(faces)),
                    "nPts": int(len(pts)),
                    "vOff": v_off,
                    "nOff": n_off,
                    "fOff": f_off,
                    "pOff": p_off,
                }
            )

    (CACHE_DIR / "atlas_meshes.bin").write_bytes(b"".join(bin_chunks))
    (CACHE_DIR / "atlas_meshes.json").write_text(
        json.dumps({"structures": meta_list, "totalBytes": byte_offset}, separators=(",", ":")),
        encoding="utf-8",
    )
    print(
        f"[meshes] {len(meta_list)} structures, {total_tris:,} tris, "
        f"{byte_offset / 1e6:.2f} MB in {time.time() - t0:.1f}s"
    )


def resample_polyline(pts: np.ndarray, n_out: int = 20) -> np.ndarray:
    """Uniformly resample a 3D polyline by arc length to n_out points."""
    if len(pts) <= 1:
        return np.repeat(pts[:1], n_out, axis=0)
    diffs = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]
    if total < 1e-6:
        return np.repeat(pts[:1], n_out, axis=0)
    t_new = np.linspace(0.0, total, n_out)
    out = np.empty((n_out, 3), dtype=np.float32)
    for d in range(3):
        out[:, d] = np.interp(t_new, cum, pts[:, d])
    return out


def build_connectome() -> None:
    t0 = time.time()
    n_pts_per_line = 20
    max_lines_per_tract = 40

    tracts_meta = []
    bin_chunks: list[bytes] = []
    byte_offset = 0
    total_lines = 0

    for fpath in sorted(CONN_DIR.glob("*.mat")):
        stem = fpath.stem
        if stem.endswith("_left"):
            hemi = "lh"
            base = stem[:-5]
        elif stem.endswith("_right"):
            hemi = "rh"
            base = stem[:-6]
        else:
            hemi = "midline"
            base = stem

        try:
            mat = sio.loadmat(str(fpath))
            fib = mat["fibers"]
        except NotImplementedError:
            with h5py.File(str(fpath), "r") as hf:
                fib = np.asarray(hf["fibers"], dtype=np.float32)
                if fib.ndim == 2 and fib.shape[0] == 4 and fib.shape[1] != 4:
                    fib = fib.T
        if fib.size == 0:
            continue

        # Split into individual streamlines by fiber ID column (index 3)
        fids = fib[:, 3]
        change_idx = np.flatnonzero(np.diff(fids) != 0) + 1
        starts = np.concatenate([[0], change_idx])
        ends = np.concatenate([change_idx, [len(fib)]])
        n_orig = len(starts)

        if n_orig > max_lines_per_tract:
            pick = np.linspace(0, n_orig - 1, max_lines_per_tract, dtype=int)
        else:
            pick = np.arange(n_orig)

        arr = np.empty((len(pick), n_pts_per_line, 3), dtype=np.float32)
        for i, idx in enumerate(pick):
            seg = fib[starts[idx] : ends[idx], :3]
            arr[i] = resample_polyline(seg, n_pts_per_line)

        raw = arr.tobytes()
        off = byte_offset
        byte_offset += len(raw)
        bin_chunks.append(raw)
        total_lines += len(pick)

        pretty, group, color = classify_tract(base)
        bmin = [round(float(x), 1) for x in arr.reshape(-1, 3).min(axis=0)]
        bmax = [round(float(x), 1) for x in arr.reshape(-1, 3).max(axis=0)]
        tracts_meta.append(
            {
                "id": stem,
                "base": base,
                "name": pretty,
                "hemi": hemi,
                "group": group,
                "color": color,
                "nOrigLines": int(n_orig),
                "nLines": int(len(pick)),
                "nPts": n_pts_per_line,
                "offset": off,
                "bbox": [bmin, bmax],
            }
        )

    (CACHE_DIR / "connectome_tracts.bin").write_bytes(b"".join(bin_chunks))
    (CACHE_DIR / "connectome_tracts.json").write_text(
        json.dumps(
            {
                "tracts": tracts_meta,
                "nPtsPerLine": n_pts_per_line,
                "totalBytes": byte_offset,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    print(
        f"[connectome] {len(tracts_meta)} tracts, {total_lines:,} streamlines, "
        f"{byte_offset / 1e6:.2f} MB in {time.time() - t0:.1f}s"
    )


def build_mri_crop() -> None:
    t0 = time.time()
    img = nib.load(str(TEMPLATE_PATH))
    aff = img.affine
    inv_aff = np.linalg.inv(aff)

    # Subcortical clinical ROI in MNI mm
    roi_min = np.array([-42.0, -46.0, -36.0, 1.0])
    roi_max = np.array([42.0, 26.0, 26.0, 1.0])
    ijk_min = np.floor((inv_aff @ roi_min)[:3]).astype(int)
    ijk_max = np.ceil((inv_aff @ roi_max)[:3]).astype(int)

    lo = np.maximum(0, np.minimum(ijk_min, ijk_max))
    hi = np.minimum(np.array(img.shape), np.maximum(ijk_min, ijk_max))

    step = 4  # 0.1 mm * 4 = 0.4 mm isotropic (~5.8 MB uint8)
    crop = stream_nii_gz_crop(
        TEMPLATE_PATH,
        (int(lo[0]), int(lo[1]), int(lo[2])),
        (int(hi[0]), int(hi[1]), int(hi[2])),
        step,
        img.get_data_dtype(),
        img.shape,
        int(img.dataobj._offset),
    ).astype(np.uint8)

    # Compute exact MNI origin and spacing of the cropped volume
    origin_mni = (aff @ np.array([lo[0], lo[1], lo[2], 1.0]))[:3]
    spacing = np.abs(np.diag(aff[:3, :3])) * step

    # Store in Fortran/C order: we'll store C-contiguous [x, y, z] so idx = (x*ny + y)*nz + z
    crop_c = np.ascontiguousarray(crop, dtype=np.uint8)
    (CACHE_DIR / "mri_subcortex.bin").write_bytes(crop_c.tobytes())
    (CACHE_DIR / "mri_subcortex.json").write_text(
        json.dumps(
            {
                "shape": [int(x) for x in crop_c.shape],
                "origin": [round(float(x), 3) for x in origin_mni],
                "spacing": [round(float(x), 4) for x in spacing],
                "dtype": "uint8",
                "totalBytes": int(crop_c.nbytes),
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    print(
        f"[mri] shape={crop_c.shape}, spacing={spacing.round(3).tolist()}, "
        f"{crop_c.nbytes / 1e6:.2f} MB in {time.time() - t0:.1f}s"
    )


def build_brain_shell() -> None:
    """Extract a smooth translucent whole-brain cortical surface from the refined 7T MNI template."""
    t0 = time.time()
    img = nib.load(str(TEMPLATE_PATH))
    aff = img.affine
    nx, ny, nz = img.shape
    vox_off = int(img.dataobj._offset)
    step = 16  # 1.6 mm isotropic whole brain -> ~124x146x119
    z_idx = list(range(0, nz, step))
    ox = len(range(0, nx, step))
    oy = len(range(0, ny, step))
    vol = np.empty((ox, oy, len(z_idx)), dtype=np.uint8)
    slice_bytes = nx * ny
    with gzip.open(TEMPLATE_PATH, "rb") as f:
        f.read(vox_off)
        cur_z = 0
        for k, tz in enumerate(z_idx):
            while cur_z < tz:
                f.read(slice_bytes)
                cur_z += 1
            raw = f.read(slice_bytes)
            arr2d = np.frombuffer(raw, dtype=np.uint8).reshape((nx, ny), order="F")
            vol[:, :, k] = arr2d[::step, ::step]
            cur_z += 1

    mask = binary_fill_holes(vol > 20)
    smooth = gaussian_filter(mask.astype(np.float32), sigma=1.15)
    pad = np.pad(smooth, 1, mode="constant", constant_values=0.0)
    verts_v, faces, _, _ = marching_cubes(pad, level=0.45)
    verts_v = (verts_v - 1.0) * step
    verts = ((verts_v @ aff[:3, :3].T) + aff[:3, 3]).astype(np.float32)
    faces = faces.astype(np.uint32)
    verts = laplacian_smooth(verts, faces, iterations=2, lam=0.35).astype(np.float32)
    normals = compute_vertex_normals(verts, faces)

    vb, nb, fb = verts.tobytes(), normals.tobytes(), faces.tobytes()
    (CACHE_DIR / "brain_shell.bin").write_bytes(vb + nb + fb)
    meta = {
        "nVerts": int(len(verts)),
        "nFaces": int(len(faces)),
        "vOff": 0,
        "nOff": len(vb),
        "fOff": len(vb) + len(nb),
        "totalBytes": len(vb) + len(nb) + len(fb),
    }
    (CACHE_DIR / "brain_shell.json").write_text(
        json.dumps(meta, separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"[brain_shell] {len(verts):,} verts, {len(faces):,} tris, "
        f"{meta['totalBytes'] / 1e6:.2f} MB in {time.time() - t0:.1f}s"
    )


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("Building FOCUS Atlas fast binary cache...")
    build_meshes()
    build_connectome()
    build_mri_crop()
    build_brain_shell()
    print("Done! Cache saved to", CACHE_DIR)


if __name__ == "__main__":
    main()
