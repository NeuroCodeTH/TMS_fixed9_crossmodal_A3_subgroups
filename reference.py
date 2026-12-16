"""Rebuild the C3 pooled nine-tracer map. Geometry is precomputed for the clinical runner."""
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FORMULA = "frozen9_formula.csv"
PET = "frozen_C3_templates.csv"
LABELS = "atlas-4S156Parcels_dseg.tsv"
REFERENCE = "fixed9_risk_and_geometry.csv"
ATLAS_HASH = "a0cbe600bd3a8ea4277bcb952919b97c9b0e2607c0dd1f54a926b6de55c5c174"
HASHES = {
    FORMULA: "dba29685f6165de995227560dc4db9995cbb6674789f15a7eba7d049dc2677f6",
    PET: "4b386bfd27f6333d7da9a80967c43b6a42e8a257a44a0a5b200ac4892a0910b9",
    LABELS: "c148e98d9c128fa73a7cfb6193fcf4b755be4db111e7b837aa470a0e25c9d799",
}
COORDS = ["x_mm", "y_mm", "z_mm"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backproject():
    for file, digest in HASHES.items():
        if sha(HERE / file) != digest:
            raise ValueError(f"Frozen C3 file changed: {file}. Restore it from the archive.")
    f = pd.read_csv(HERE / FORMULA).sort_values("feature_order")
    if len(f) != 9 or not f.feature.is_unique or not f.formula_id.eq("ABS_pooled_fixed9").all():
        raise ValueError("Expected ABS_pooled_fixed9.")
    pet = pd.read_csv(HERE / PET).set_index("ROI").sort_index()[f.feature.tolist()]
    ref = pd.read_csv(HERE / LABELS, sep="\t").set_index("index").sort_index()[["label"]]
    for table in (pet, ref):
        if not np.array_equal(table.index, np.arange(1, 157)):
            raise ValueError("4S156 label mismatch.")
    ref.index.name = "roi_label"
    good = np.isfinite(pet).all(axis=1)
    if pet.index[~good].tolist() != [113, 114, 127, 128]:
        raise ValueError("Unexpected C3 PET coverage.")
    x = pet.loc[good]
    # C3 PC1 axis is sign-reversed once for risk. No mRS or TMS data enter the map.
    axis = -((x - x.mean()) / x.std(ddof=0)) @ f.oriented_pc1_weight.to_numpy()
    ref["risk_map_z"] = (axis - axis.mean()) / axis.std(ddof=1)
    ref["n_finite_pet"] = np.isfinite(pet).sum(axis=1)
    ref["missing_pet"] = ["|".join(pet.columns[~row]) for row in np.isfinite(pet).to_numpy()]
    ref["block"] = np.select([ref.index <= 50, ref.index <= 100, ref.index <= 146],
                             ["cortex_L", "cortex_R", "subcortex"], default="cerebellum")
    if (int(ref.risk_map_z.gt(0).sum()), int(ref.risk_map_z.lt(0).sum())) != (51, 101):
        raise ValueError("Unexpected risk-map direction.")
    return ref


def load():
    ref = backproject()
    geom = pd.read_csv(HERE / REFERENCE, index_col="roi_label").sort_index()
    if not (geom.index.equals(ref.index) and geom.label.equals(ref.label)
            and np.allclose(geom.risk_map_z, ref.risk_map_z, equal_nan=True, atol=1e-12, rtol=0)
            and np.isfinite(geom[COORDS]).all().all() and (geom.n_atlas_voxels > 0).all()):
        raise ValueError("Atlas geometry and C3 map disagree.")
    return ref.join(geom[COORDS + ["n_atlas_voxels"]])


def export(atlas):
    import nibabel as nib
    from scipy.ndimage import center_of_mass
    if sha(atlas) != ATLAS_HASH:
        raise ValueError("Expected the original 4S156 MNI152NLin6Asym 1 mm atlas.")
    ref = backproject()
    img = nib.load(atlas)
    indices = np.asarray(img.dataobj, dtype=np.int16)
    if not np.array_equal(np.unique(indices), np.arange(157)):
        raise ValueError("Unexpected NIfTI labels.")
    ijk = center_of_mass(np.ones(indices.shape, dtype=np.uint8), indices, ref.index.to_numpy())
    ref[COORDS] = nib.affines.apply_affine(img.affine, np.asarray(ijk))
    ref["n_atlas_voxels"] = np.bincount(indices.ravel())[1:]
    ref.to_csv(HERE / REFERENCE, encoding="utf-8-sig")
    values = np.r_[np.nan, ref.risk_map_z.to_numpy()][indices].astype(np.float32)
    risk = nib.Nifti1Image(values, img.affine, img.header.copy())
    risk.set_data_dtype(np.float32)
    risk.header.set_intent("none")
    nib.save(risk, HERE / "C3_fixed9_risk_4S156.nii.gz")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Optional rebuild only: python reference.py <path-to-original-4S156-atlas.nii.gz>")
    export(Path(sys.argv[1]))
