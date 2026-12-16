#!/usr/bin/env python3
"""Re-run A3 using the saved, paired 4S156 FDC and zALFF maps."""

import argparse
import json
from pathlib import Path
import re
import sys

from run_crossmodal import save, reference, spatial
from tms_inputs import ID, ROI, SCOPES, key, patient
import numpy as np
import pandas as pd


def historical_ids(path, id_column, expected):
    suffix = path.suffix.lower()
    if suffix == ".txt":
        values = path.read_text(encoding="utf-8-sig").splitlines()
    else:
        if suffix in (".xlsx", ".xlsm"):
            data = pd.read_excel(path, dtype=str)
        elif suffix in (".csv", ".tsv"):
            data = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",",
                               dtype=str, encoding="utf-8-sig")
        else:
            raise ValueError("Historical IDs must be in .txt, .csv, .tsv or .xlsx.")
        if id_column not in data:
            raise ValueError(f"{path}: specify the TMS ID column with --id-column.")
        values = data[id_column].dropna().tolist()
    ids = []
    for value in values:
        value = key(value)
        if not value:
            continue
        if not re.fullmatch(r"\d+(?:\.0+)?|(?:sub[-_ ]*)?tms[-_ ]*\d+(?:[-_ ]*ses[-_ ]*\d+)?", value):
            raise ValueError(f"{path}: {value!r} is not a TMS ID. Map anonymized IDs to TMS IDs first.")
        sid = patient(value)
        if sid is None:
            raise ValueError(f"{path}: {value!r} is not from ses01.")
        ids.append(sid)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate IDs after normalization.")
    if len(ids) != expected:
        print(f"WARNING: historical roster has {len(ids)} IDs, expected {expected}. Check the roster.",
              file=sys.stderr)
    if not ids:
        raise ValueError(f"{path}: no IDs.")
    return pd.Index(sorted(ids), name=ID)


def flag(values):
    decoded = values.astype("string").str.strip().str.casefold().map({"true": True, "false": False})
    if decoded.isna().any():
        raise ValueError(f"{values.name}: expected True/False as exported by run_crossmodal.py.")
    return decoded.astype(bool)


def read_paired_data(folder, ref):
    people = pd.read_csv(folder / "patient_scores.csv", dtype={ID: str}).set_index(ID)
    if not people.index.is_unique or people.index.hasnans:
        raise ValueError("Expected one nonempty ID per row in patient_scores.csv.")
    regions = pd.read_csv(folder / "patient_roi_pairs.csv", dtype={ID: str})
    expected = ref.risk_map_z.dropna()
    if not regions[ROI].isin(expected.index).all():
        raise ValueError("ROI IDs do not match the fixed9 common support.")
    if not np.allclose(regions.risk_map_z, regions[ROI].map(expected), rtol=0, atol=1e-12):
        raise ValueError("Risk weights in the saved ROI pairs do not match the frozen C3 map.")
    values = ["fdc_spatial_z", "zalff_spatial_z"]
    if not np.isfinite(regions[values].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite FDC or zALFF found in saved ROI pairs.")
    x, y = (regions.pivot(index=ID, columns=ROI, values=v).sort_index() for v in values)
    people = people.sort_index()
    for scope in SCOPES:
        people[scope] = flag(people[scope])
    if not x.index.equals(people.index[people.all_paired]) or not x.notna().equals(y.notna()):
        raise ValueError("Patient scores and ROI pairs disagree. Use output files from the same run.")
    if not x.notna().sum(axis=1).eq(people.loc[x.index, "n_shared"]).all():
        raise ValueError("Recorded and actual ROI counts disagree.")
    if not np.isfinite(people.loc[x.index, "within_r"].to_numpy(dtype=float)).all():
        raise ValueError("Missing within-patient spatial correlations in patient_scores.csv.")
    return people, x, y


def summarize(ids, x, y, ref, min_rois, draws, rng):
    common = x.columns[x.loc[ids].notna().all(axis=0)] if len(ids) else x.columns[:0]
    record = dict(analysis="A3_within_spatial", n=len(ids), n_common_rois=len(common), status="ok",
                  estimate=np.nan, ci95_low=np.nan, ci95_high=np.nan, p_primary=np.nan,
                  p_identity_perm=np.nan)
    if len(ids) < 4:
        record["status"] = "insufficient_pairs"
    elif len(common) < min_rois:
        record["status"] = "too_few_common_rois"
    else:
        a, b = x.loc[ids, common].to_numpy(), y.loc[ids, common].to_numpy()
        if np.any(np.ptp(a, axis=1) <= 1e-12) or np.any(np.ptp(b, axis=1) <= 1e-12):
            record["status"] = "constant_map_on_common_mask"
        else:
            stats, _, _ = spatial.group_spatial(a, b, ref.loc[common], draws, rng)
            record.update(stats)
    return record, common


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=Path("TMS_fixed9_crossmodal_results"))
    p.add_argument("--historical-ids", type=Path, help="Original inclusion roster, with actual TMS IDs")
    p.add_argument("--id-column", default=ID, help="Roster ID column for CSV, TSV or Excel")
    p.add_argument("--expected-historical-n", type=int, default=50, help="Expected number on the roster")
    p.add_argument("--out-dir", type=Path, help="Default: a3_subgroups inside --results-dir")
    a = p.parse_args()
    ref = reference.load()
    source = a.results_dir
    destination = a.out_dir or source / "a3_subgroups"
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Output directory is not empty: {destination}. Set --out-dir to a fresh path.")
    people, x, y = read_paired_data(source, ref)
    config_path = source / "analysis_config.json"
    settings = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    old_args = settings.get("arguments", {})
    seed = int(old_args.get("seed", 20261216))
    draws = int(old_args.get("permutations", 9999))
    min_rois = int(old_args.get("min_common_rois", 100))
    geometry_hash = reference.sha(reference.HERE / reference.REFERENCE)
    if settings.get("geometry_sha256", geometry_hash) != geometry_hash:
        raise ValueError("Saved and current atlas geometry differ.")
    original_masks = {scope: people.index[people[scope] & people.all_paired] for scope in SCOPES}
    masks = list(original_masks.items())
    both = people.all_paired & people.mrs_available & people.mrs_3m_available
    masks.append(("mrs_and_3m_available", people.index[both]))
    audit = None
    if a.historical_ids:
        requested = historical_ids(a.historical_ids, a.id_column, a.expected_historical_n)
        admitted = requested.intersection(x.index)
        masks.append(("historical_roster", admitted))
        audit = pd.DataFrame({ID: requested,
                              "status": people["pair_status"].reindex(requested).fillna("not_in_current_data"),
                              "included_in_A3": requested.isin(admitted)})
        if len(admitted) != len(requested):
            print(f"WARNING: {len(admitted)} of {len(requested)} historical IDs have usable current data. "
                  "See historical_roster_match.csv.", file=sys.stderr)
    results, roi_tables = [], []
    cache = {}
    for j, (name, ids) in enumerate(masks):
        rng = np.random.default_rng([seed, 20, j, 1])
        # Reproduce original subgroup seeding and reuse the mRS3m result if the joint cohort is identical.
        if name == "mrs_and_3m_available" and ids.equals(original_masks["mrs_3m_available"]):
            record, common = cache["mrs_3m_available"]
        else:
            record, common = summarize(ids, x, y, ref, min_rois, draws, rng)
        cache[name] = (record, common)
        n_listed = len(audit) if name == "historical_roster" else len(ids)
        observed = people.loc[ids, "within_r"].to_numpy()
        descriptive = np.tanh(spatial.fisher(observed).mean()) if len(observed) else np.nan
        results.append(dict(subgroup=name, n_listed=n_listed,
                            descriptive_r_individual_masks=descriptive, **record))
        roi_tables.append(pd.DataFrame({"subgroup": name, ROI: ref.index, "label": ref.label.to_numpy(),
                                        "in_group_common_mask": ref.index.isin(common)}))
    destination.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(results)
    save(table, destination, "a3_subgroup_summary")
    save(pd.concat(roi_tables, ignore_index=True), destination, "a3_common_rois")
    if audit is not None:
        save(audit, destination, "historical_roster_match")
    info = dict(results_dir=str(source.resolve()), seed=seed, permutations=draws, min_common_rois=min_rois,
                geometry_sha256=geometry_hash, historical_file_sha256=reference.sha(a.historical_ids)
                if a.historical_ids else None)
    info["input_sha256"] = {name: reference.sha(source / name)
                            for name in ("patient_scores.csv", "patient_roi_pairs.csv")}
    info["p_values"] = "Raw two-sided A3 subgroup P values. Any historical roster is a sensitivity analysis."
    (destination / "a3_settings.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(table[["subgroup", "n_listed", "n", "n_common_rois", "status", "estimate",
                 "ci95_low", "ci95_high", "p_primary", "p_identity_perm"]].to_string(index=False))
    print("Output:", destination.resolve())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc
