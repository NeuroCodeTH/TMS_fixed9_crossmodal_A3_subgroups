#!/usr/bin/env python3
"""Three paired TMS ses01 FDC and zALFF analyses on the new frozen C3 fixed9 map."""
from __future__ import annotations

import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr, rankdata

import reference
import spatial
from tms_inputs import (arguments, clinical, group_labels, patient, read_alff, unique_index,
                        FDC_COLS, ID, ROI, SCOPES)


def standardized(x):
    return (x - x.mean()) / x.std(ddof=1)


def read_fdc(path):
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype={ID: str})
    if not set([ID] + FDC_COLS).issubset(frame):
        raise ValueError("Expected signed means with subject_id and ROI_001 to ROI_156.")
    frame[ID] = frame[ID].map(patient)
    frame = unique_index(frame, path)[FDC_COLS].astype(float)
    # Match C3 ABS: take magnitude after averaging the signed voxel T values in each ROI.
    x = frame.abs().replace([np.inf, -np.inf], np.nan)
    x.columns = np.arange(1, 157)
    if not (frame < 0).any().any():
        print("WARNING: no negative values found. Check that input is the signed ROI mean CSV.", file=sys.stderr)
    return x


def qc(x, y, t, minimum):
    if len(t) < minimum:
        return "too_few_rois"
    if min(np.sum(t > 0), np.sum(t < 0)) < 10:
        return "too_few_rois_per_sign"
    if x.std(ddof=1) <= 1e-12:
        return "constant_fdc"
    if y.std(ddof=1) <= 1e-12:
        return "constant_zalff"
    return "ok"


def scores(x, y, t):
    # Both modalities are spatially standardized on exactly the same parcels.
    result = {}
    pos, neg = t > 0, t < 0
    for name, u in (("fdc", x), ("zalff", y)):
        u = standardized(u)
        plus = np.average(u[pos], weights=t[pos])
        minus = np.average(u[neg], weights=-t[neg])
        result.update({name + "_positive": plus, name + "_negative": minus,
                       name + "_contrast": plus - minus,
                       name + "_risk_r": np.corrcoef(u, t)[0, 1]})
    result["within_r"] = np.corrcoef(x, y)[0, 1]
    return result


def pair_maps(fdc, alff, ref, clinic, groups, a):
    t = ref.risk_map_z.to_numpy(float)
    runs = []
    visits = {}
    for (sid, run), part in alff.groupby([ID, "run_id"], sort=True):
        x = fdc.loc[sid].to_numpy(float) if sid in fdc.index else np.full(156, np.nan)
        g = part.set_index(ROI).reindex(ref.index)
        y = g.zALFF.to_numpy(float)
        keep = (np.isfinite(t) & np.isfinite(x) & np.isfinite(y) & g.n_valid_voxels.gt(0).to_numpy()
                & g.coverage_fraction.between(a.min_coverage, 1.).to_numpy())
        state = qc(x[keep], y[keep], t[keep], a.min_rois) if sid in fdc.index else "no_fdc"
        runs.append({ID: sid, "run_id": run, "n_shared": int(keep.sum()), "status": state,
                     "n_positive": int((t[keep] > 0).sum()), "n_negative": int((t[keep] < 0).sum())})
        if state == "ok":
            visits.setdefault(sid, []).append(np.where(keep, y, np.nan))
    runs = pd.DataFrame(runs)
    ids = sorted(set(fdc.index) | set(alff[ID]) | set(clinic.index))
    people = clinic.reindex(pd.Index(ids, name=ID)).copy()
    people["clinical_match"] = people.index.isin(clinic.index)
    people["eligible_group"] = people.group.isin(groups) if groups else True
    people["n_runs"] = runs.groupby(ID).size().reindex(people.index, fill_value=0)
    people["n_runs_passing"] = [len(visits.get(i, [])) for i in ids]
    people["pair_status"] = "no_zalff"
    region_rows = []
    for sid in ids:
        if not people.at[sid, "eligible_group"]:
            people.at[sid, "pair_status"] = "outside_group"
            continue
        if sid not in fdc.index:
            people.at[sid, "pair_status"] = "no_fdc"
            continue
        if sid not in visits:
            if people.at[sid, "n_runs"]:
                people.at[sid, "pair_status"] = "all_runs_failed_qc"
            continue
        scans = np.stack(visits[sid])
        keep = np.isfinite(scans).all(axis=0)
        x = fdc.loc[sid].to_numpy(float)[keep]
        v = scans[:, keep]
        if keep.sum() < a.min_rois or np.any(v.std(axis=1, ddof=1) <= 1e-12):
            people.at[sid, "pair_status"] = "failed_repeat_run_intersection"
            continue
        # Each accepted run contributes one spatially standardized map, never a new patient.
        y = ((v - v.mean(axis=1, keepdims=True)) / v.std(axis=1, keepdims=True, ddof=1)).mean(axis=0)
        state = qc(x, y, t[keep], a.min_rois)
        people.at[sid, "pair_status"] = state
        if state != "ok":
            continue
        info = scores(x, y, t[keep])
        info.update(n_shared=int(keep.sum()), n_positive=int((t[keep] > 0).sum()),
                    n_negative=int((t[keep] < 0).sum()))
        for key, value in info.items():
            people.at[sid, key] = value
        region_rows.append(pd.DataFrame({ID: sid, ROI: ref.index[keep], "label": ref.label.values[keep],
            "risk_map_z": t[keep], "abs_mean_fdc": x, "fdc_spatial_z": standardized(x),
            "zalff_spatial_z": standardized(y)}))
    people["all_paired"] = people.pair_status.eq("ok")
    people["mrs_available"] = people.all_paired & people.mrs.notna()
    people["mrs_3m_available"] = people.all_paired & people.mrs_3m.notna()
    people["mrs_only_no_3m"] = people.mrs_available & ~people.mrs_3m_available
    regions = pd.concat(region_rows, ignore_index=True) if region_rows else pd.DataFrame()
    return people, runs, regions


def association(x, y, draws, rng):
    if np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return dict(status="constant_variable")
    test = pearsonr(x, y)
    ci = test.confidence_interval(confidence_level=.95)
    u, v = rankdata(x), rankdata(y)
    u -= u.mean()
    v -= v.mean()
    obs = np.dot(u, v)
    count = 0
    for start in range(0, draws, 512):
        b = min(draws - start, 512)
        perm = rng.permuted(np.broadcast_to(v, (b, len(v))), axis=1)
        count += int(np.sum(np.abs(perm @ u) >= abs(obs) - 1e-12))
    return dict(estimate=test.statistic, ci95_low=ci.low, ci95_high=ci.high,
                p_primary=test.pvalue, spearman_rho=obs / (np.linalg.norm(u) * np.linalg.norm(v)),
                p_spearman_perm=(count + 1) / (draws + 1))


def bh(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.clip(adjusted[np.argsort(order)], 0, 1)


def holm_three(p):
    # Keep all three hypotheses in the family even if one is not estimable.
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.maximum.accumulate(np.nan_to_num(p[order], nan=1.) * np.arange(3, 0, -1))
    return np.where(np.isfinite(p), np.minimum(1., q[np.argsort(order)]), np.nan)


def contrast_check(people, ref):
    """When all 152 regions are present, A1 is a constant times A2 for each modality."""
    t = ref.risk_map_z.dropna().to_numpy()
    scale = (len(t) - 1) / t[t > 0].sum()
    complete = people.all_paired & people.n_shared.eq(len(t))
    rows = []
    for modality in ("fdc", "zalff"):
        delta = people[modality + "_contrast"] - scale * people[modality + "_risk_r"]
        if complete.any() and delta.loc[complete].abs().max() > 1e-10:
            raise ValueError("Direction contrast and map similarity disagree on full support.")
        rows.append(dict(modality=modality, n_paired=int(people.all_paired.sum()),
                         n_complete_152=int(complete.sum()), full_mask_scale=scale,
                         max_abs_error_complete=delta.loc[complete].abs().max(),
                         max_abs_difference_all_masks=delta.abs().max()))
    return pd.DataFrame(rows)


def individual_tests(people, x, y, ref, a):
    # Group identical masks for efficiency without filling any missing data.
    masks = {}
    for sid, row in x.iterrows():
        labels = tuple(row.dropna().index)
        masks.setdefault(labels, []).append(sid)
    for j, (labels, ids) in enumerate(masks.items()):
        cols = list(labels)
        observed, null = spatial.spatial_null(x.loc[ids, cols], y.loc[ids, cols], ref.loc[cols],
                                             a.permutations, np.random.default_rng([a.seed, 10, j]))
        if not np.allclose(observed, people.loc[ids, "within_r"], atol=1e-12):
            raise ValueError("Individual spatial correlation check failed.")
        people.loc[ids, "within_p_spatial"] = spatial.tails(observed, null)
        people.loc[ids, "within_null_mean_r"] = null.mean(axis=0)
    ix = people.all_paired
    people.loc[ix, "within_q_bh"] = bh(people.loc[ix, "within_p_spatial"])


def analyze(people, regions, ref, a):
    x = regions.pivot(index=ID, columns=ROI, values="fdc_spatial_z")
    y = regions.pivot(index=ID, columns=ROI, values="zalff_spatial_z")
    if not (x.notna().equals(y.notna()) and x.index.equals(people.index[people.all_paired])):
        raise ValueError("Mismatched subjects or ROI masks across modalities.")
    individual_tests(people, x, y, ref, a)
    summary, common_scores, support = [], [], []
    for j, scope in enumerate(SCOPES[:1] if a.no_clinical else SCOPES):
        d = people.loc[people[scope]]
        ids = d.index
        cols = x.columns[x.loc[ids].notna().all(axis=0)] if len(ids) else []
        support.append(pd.DataFrame({"subgroup": scope, ROI: ref.index, "label": ref.label,
            "n_subjects_with_roi": x.loc[ids].notna().sum().reindex(ref.index, fill_value=0),
            "in_group_common_mask": ref.index.isin(cols)}))
        for k, method in enumerate(("A1_contrast", "A2_risk_similarity", "A3_within_spatial")):
            # Share the same rank permutations across A1 and A2 on an identical subgroup.
            rng = np.random.default_rng([a.seed, 20, j, int(k == 2)])
            row = dict(subgroup=scope, analysis=method, n=len(ids), status="ok",
                       statistic="pearson_r" if k < 2 else "tanh_mean_fisher_z",
                       test="pearson_two_sided" if k < 2 else "joint_moran_two_sided",
                       estimate=np.nan, ci95_low=np.nan, ci95_high=np.nan, p_primary=np.nan,
                       n_roi_min=d.n_shared.min(), n_roi_max=d.n_shared.max())
            if k == 2:
                row["n_common_rois"] = len(cols)
                if len(d):
                    row["descriptive_r_individual_masks"] = np.tanh(spatial.fisher(d.within_r.to_numpy()).mean())
            if len(ids) < 4:
                row["status"] = "insufficient_pairs"
            elif k < 2:
                suffix = "contrast" if k == 0 else "risk_r"
                row.update(association(d["fdc_" + suffix].to_numpy(), d["zalff_" + suffix].to_numpy(),
                                       a.permutations, rng))
            elif len(cols) < a.min_common_rois:
                row["status"] = "too_few_common_rois"
            else:
                xx, yy = x.loc[ids, cols].to_numpy(), y.loc[ids, cols].to_numpy()
                if np.any(np.ptp(xx, axis=1) <= 1e-12) or np.any(np.ptp(yy, axis=1) <= 1e-12):
                    row["status"] = "constant_map_on_common_mask"
                else:
                    stats, rs, ps = spatial.group_spatial(xx, yy, ref.loc[cols], a.permutations, rng)
                    row.update(stats)
                    common_scores.extend({ID: sid, "subgroup": scope, "n_common_rois": len(cols),
                                          "within_r_common": r, "p_spatial_common": p}
                                         for sid, r, p in zip(ids, rs, ps))
            summary.append(row)
    results = pd.DataFrame(summary)
    primary = results.subgroup.eq("all_paired")
    results.loc[primary, "p_holm_all_3"] = holm_three(results.loc[primary, "p_primary"])
    detail = pd.DataFrame(common_scores, columns=[ID, "subgroup", "n_common_rois", "within_r_common",
                                                  "p_spatial_common"])
    return results, detail, pd.concat(support, ignore_index=True)


def save(table, folder, name):
    table.to_csv(folder / (name + ".csv"), encoding="utf-8-sig", index=False)


def main():
    a = arguments()
    ref = reference.load()
    if a.no_clinical:
        clinic = pd.DataFrame(columns=["group", "mrs", "mrs_3m"], index=pd.Index([], name=ID))
        columns, groups = {}, []
    else:
        clinic, columns = clinical(a)
        groups = group_labels(clinic, a.include_group)
    fdc = read_fdc(a.signed_roi)
    alff, files = read_alff(a.alff_input, ref)
    people, runs, regions = pair_maps(fdc, alff, ref, clinic, groups, a)
    folder = a.out_dir
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"Output directory is not empty: {folder}. Set --out-dir to a fresh path.")
    folder.mkdir(parents=True, exist_ok=True)
    save(runs, folder, "run_qc")
    save(ref.reset_index(), folder, "risk_map_used")
    save(people.reset_index(), folder, "patient_scores")
    if regions.empty:
        raise ValueError("No valid pairs. Review patient_scores.csv and run_qc.csv.")
    matched = people.loc[people.all_paired, "clinical_match"]
    if not a.no_clinical and not matched.any():
        raise ValueError("No clinical ID matches. Check the workbook ID column or use --no-clinical.")
    if not a.no_clinical and not matched.all():
        print("WARNING: some imaging pairs have no clinical match. Check patient_scores.csv.", file=sys.stderr)
    check = contrast_check(people, ref)
    summary, detail, support = analyze(people, regions, ref, a)
    group_counts = people.groupby("group", dropna=False)[SCOPES].sum().reset_index()
    for name, table in [("analysis_summary", summary), ("patient_scores", people.reset_index()),
                        ("patient_roi_pairs", regions), ("group_common_rois", support),
                        ("group_common_scores", detail), ("group_qc", group_counts),
                        ("contrast_vs_similarity_check", check)]:
        save(table, folder, name)
    cfg = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
               references=reference.HASHES, atlas_sha256=reference.ATLAS_HASH,
               geometry_sha256=reference.sha(reference.HERE / reference.REFERENCE),
               formula="C3 ABS_pooled_fixed9, negative of oriented loadings, common finite PET support",
               clinical_columns=columns, group_filter=groups, source_alff_files=len(files),
               fdc="abs(mean(T)) from signed ROI means", session="ses01",
               runs="per-run spatial z, equal mean on within-patient common support, restandardize",
               spatial_model="joint singleton MSR, inverse MNI centroid distance, L/R cortex, subcortex, cerebellum",
               correction="Holm over the three all_paired tests only, BH over individual spatial tests",
               python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
    (folder / "analysis_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary[["subgroup", "analysis", "n", "status", "estimate", "ci95_low",
                   "ci95_high", "p_primary", "p_holm_all_3"]].to_string(index=False))
    print("A1 and A2 are proportional for complete 152-ROI masks. See contrast_vs_similarity_check.csv.")
    print("Results:", folder.resolve())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc
