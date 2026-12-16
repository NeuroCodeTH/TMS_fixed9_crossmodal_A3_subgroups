#!/usr/bin/env python3
"""Reproduce the voxel audit using three public Hansen PET files and the 4S156 atlas.

Requires NumPy, pandas, SciPy and nibabel. Download the three .nii files independently
from https://github.com/netneurolab/hansen_receptors/tree/main/data/PET_nifti_images
and pass their directory via --pet-dir. This script makes no network requests.

Use the original MNI152NLin6Asym 1 mm 4S156 atlas as --atlas. The reported old
parcel mean uses every finite voxel. The comparison to frozen C3 uses only finite
nonzero voxels and leaves a parcel missing when none are available.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import affine_transform


HERE = Path(__file__).resolve().parent
PET_SOURCE = 'https://raw.githubusercontent.com/netneurolab/hansen_receptors/main/data/PET_nifti_images/'
PET_FILES = {
    '5HT2A': (
        '5HT2a_cimbi_hc29_beliveau.nii',
        '69593fb48995ffa015671ab57e06b6fbcfe2b4d39799a7bbd76b70ac70cdd68a',
    ),
    '5HT4': (
        '5HT4_sb20_hc59_beliveau.nii',
        '00766c2b61d587a944926afcba185578beec36bdc228fa440b345f793c3c419a',
    ),
    '5HTT': (
        '5HTT_dasb_hc100_beliveau.nii',
        '3555671acd43f786a0c91dac96b8befe5b7f539799beb60970583bd98480081b',
    ),
}
TARGETS = {
    113: 'Left mammillary nucleus',
    114: 'Left subthalamic nucleus',
    127: 'Right mammillary nucleus',
    128: 'Right subthalamic nucleus',
}
ATOL = 1e-10


def load_pet_on_atlas(source, atlas):
    image = nib.load(source)
    volume = image.get_fdata(dtype=np.float64)
    if volume.ndim == 4 and volume.shape[3] == 1:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise ValueError(f'Expected a single PET volume in {source.name}.')

    to_pet = np.linalg.solve(image.affine, atlas.affine)
    if volume.shape == atlas.shape:
        if np.allclose(to_pet, np.eye(4), atol=1e-8, rtol=0):
            return volume, 'same_grid'
        flip_x = np.diag([-1.0, 1.0, 1.0, 1.0])
        flip_x[0, 3] = volume.shape[0] - 1
        if np.allclose(to_pet, flip_x, atol=1e-8, rtol=0):
            return volume[::-1], 'exact_x_axis_reversal'

    resampled = affine_transform(
        volume, to_pet[:3, :3], offset=to_pet[:3, 3], output_shape=atlas.shape,
        order=1, mode='constant', cval=np.nan,
    )
    return resampled, 'linear_to_atlas'


def roi_summary(roi_labels, values, valid):
    counts = np.bincount(roi_labels[valid], minlength=157)
    sums = np.bincount(roi_labels[valid], weights=values[valid], minlength=157)
    means = np.divide(sums, counts, out=np.full(157, np.nan), where=counts != 0)
    return counts, means


def run_audit(pet_dir, atlas_path):
    frozen_path = HERE / 'frozen_C3_templates.csv'
    frozen = pd.read_csv(frozen_path).set_index('ROI').sort_index()
    names = pd.read_csv(HERE / 'atlas-4S156Parcels_dseg.tsv', sep='\t').set_index('index')['label']
    atlas = nib.load(atlas_path)
    label_grid = np.asanyarray(atlas.dataobj)
    if atlas.ndim != 3 or not np.array_equal(np.unique(label_grid), np.arange(157)):
        raise ValueError('Expected 3D 4S156 atlas labels 0–156.')
    if not np.array_equal(frozen.index, np.arange(1, 157)) or not names.index.is_unique:
        raise ValueError('Frozen PET table or atlas lookup has invalid ROI labels.')
    in_atlas = label_grid > 0
    roi_labels = label_grid[in_atlas].astype(np.int16)
    n_atlas = np.bincount(roi_labels, minlength=157)
    atlas_hash = sha256(atlas_path.read_bytes()).hexdigest()
    frozen_hash = sha256(frozen_path.read_bytes()).hexdigest()
    records = []

    for tracer, (filename, expected_hash) in PET_FILES.items():
        source = pet_dir / filename
        observed_hash = sha256(source.read_bytes()).hexdigest()
        if observed_hash != expected_hash:
            raise ValueError(f'{filename} does not match the archived official file SHA-256.')
        volume, alignment = load_pet_on_atlas(source, atlas)
        values = volume[in_atlas]
        finite = np.isfinite(values)
        nonzero = finite & (values != 0)
        n_finite, mean_finite = roi_summary(roi_labels, values, finite)
        n_nonzero, mean_nonzero = roi_summary(roi_labels, values, nonzero)
        feature = source.stem.lower()
        expected = frozen[feature].to_numpy(dtype=float)
        computed = mean_nonzero[1:]
        mask_matches = np.array_equal(np.isfinite(computed), np.isfinite(expected))
        paired = np.isfinite(computed) & np.isfinite(expected)
        errors = np.abs(computed[paired] - expected[paired])
        max_error = errors.max() if errors.size else np.nan
        for roi, region in TARGETS.items():
            records.append({
                'tracer': tracer,
                'frozen_feature': feature,
                'roi_label': roi,
                'roi_name': names.loc[roi],
                'anatomical_region': region,
                'n_atlas_voxels': int(n_atlas[roi]),
                'n_finite_voxels': int(n_finite[roi]),
                'n_zero_voxels': int(n_finite[roi] - n_nonzero[roi]),
                'n_nonzero_voxels': int(n_nonzero[roi]),
                'old_mean_including_finite_zeros': mean_finite[roi],
                'mean_excluding_zeros': mean_nonzero[roi],
                'frozen_c3_mean': expected[roi - 1],
                'n_frozen_finite_rois': int(np.isfinite(expected).sum()),
                'n_recomputed_finite_rois': int(np.isfinite(computed).sum()),
                'n_compared_finite_rois': int(paired.sum()),
                'finite_roi_mask_matches': mask_matches,
                'max_abs_error_across_compared_rois': max_error,
                'comparison_atol': ATOL,
                'atlas_alignment': alignment,
                'official_source_url': PET_SOURCE + filename,
                'source_sha256': observed_hash,
                'atlas_sha256': atlas_hash,
                'frozen_c3_templates_sha256': frozen_hash,
            })
    return pd.DataFrame.from_records(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pet-dir', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=HERE / 'pet_voxel_audit.csv')
    args = parser.parse_args()
    audit = run_audit(args.pet_dir, args.atlas)
    audit.to_csv(args.out, index=False, na_rep='NA')

    matches = audit['finite_roi_mask_matches'].all() and audit['n_compared_finite_rois'].eq(152).all()
    accurate = audit['max_abs_error_across_compared_rois'].le(ATOL).all()
    all_zero = (audit['n_nonzero_voxels'].eq(0).all()
                and audit['n_finite_voxels'].eq(audit['n_atlas_voxels']).all())
    if not (matches and accurate and all_zero):
        raise SystemExit(f'The PET voxel audit differs from the frozen reference. See {args.out}.')
    print(f'Verified {len(audit)} tracer/ROI pairs and 152 frozen ROI means per tracer. {args.out}')


if __name__ == '__main__':
    main()
