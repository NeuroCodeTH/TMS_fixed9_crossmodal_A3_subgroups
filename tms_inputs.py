"""Validated TMS ses01 ID, clinical sheet and atlas-based fMRI input handling."""
import argparse
import re
import sys
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/data02/linzhenzong/GB2/Pan-neuro")
ID = "subject_id"
ROI = "roi_label"
LABELS = np.arange(1, 157)
FDC_COLS = [f"ROI_{i:03d}" for i in LABELS]
SCOPES = ["all_paired", "mrs_only_no_3m", "mrs_3m_available", "mrs_available"]
ID_RE = re.compile(r"(?:sub[-_ ]*)?(?:tms[-_ ]*)?(\d+)(?:\.0+)?(?:[-_ ]*ses[-_ ]*(\d+))?")
EMPTY = {"", "-", "--", "/", "na", "n/a", "nan", "none", "null", "未知", "不详", "缺失", "失访"}


def arguments():
    p = argparse.ArgumentParser(description="TMS ses01 fixed9 cross-modal analyses (4S156, 152 supported parcels)")
    p.add_argument("--root", type=Path, default=ROOT, help="Pan-neuro root")
    p.add_argument("--signed-roi", type=Path, help="156 signed ROI means, before taking absolute values")
    p.add_argument("--alff-input", type=Path, help="4S156 directory or long TSV")
    p.add_argument("--clinical-file", type=Path)
    p.add_argument("--clinical-sheet", help="Excel sheet name (default: first sheet)")
    p.add_argument("--clinical-header-row", type=int, default=1)
    for opt in ("id", "mrs", "mrs3", "group"):
        p.add_argument(f"--{opt}-column")
    p.add_argument("--include-group", action="append", help="Exact patient group label, repeatable")
    p.add_argument("--min-rois", type=int, default=125)
    p.add_argument("--min-coverage", type=float, default=0.0, help="ROI minimum coverage, default no extra cutoff")
    p.add_argument("--permutations", type=int, default=9999, help="Number of permutations and bootstrap draws")
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--out-dir", type=Path, default=Path("TMS_fixed9_crossmodal_results"))
    p.add_argument("--min-common-rois", type=int, default=100, help="Across-patient common mask for group spatial test")
    p.add_argument("--no-clinical", action="store_true", help="Imaging only, no clinical subgroups")
    a = p.parse_args()
    if a.no_clinical and a.include_group:
        p.error("--include-group requires a clinical workbook.")
    if not 20 <= a.min_common_rois <= 152 or a.permutations < 99:
        p.error("Use at least 99 draws and a common mask minimum between 20 and 152.")
    if not (20 <= a.min_rois <= 152 and 0 <= a.min_coverage <= 1 and
            a.clinical_header_row >= 1 and a.permutations > 0 and a.seed >= 0):
        p.error("Check ROI minimum (20-152), coverage (0-1), header row, seed and permutation count.")
    base = a.root / "TMS_FDC_NT"
    a.signed_roi = a.signed_roi or base / "4S156/FDC_signed_mean_QC_4S156.csv"
    a.alff_input = a.alff_input or a.root / "TMS_ses01_ALFF/4S156"
    a.clinical_file = a.clinical_file or base / "TMS_INFO.xlsx"
    return a


def key(x):
    return unicodedata.normalize("NFKC", str(x)).strip().casefold()


def patient(x):
    """Normalize documented TMS sequence numbers and exclude explicit non-baseline visits."""
    m = ID_RE.fullmatch(key(x))
    if not m or int(m[1]) < 1:
        raise ValueError(f"Unrecognized TMS identifier {x!r}. Check the ID column.")
    if m[2] is not None and int(m[2]) != 1:
        return None
    return f"TMS{int(m[1]):03d}"


def unique_index(d, source):
    d = d.dropna(subset=[ID]).set_index(ID)
    if d.index.has_duplicates:
        raise ValueError(f"{source}: duplicate ses01 IDs after normalization: "
                         f"{d.index[d.index.duplicated()].unique()[:5].tolist()}")
    if d.empty:
        raise ValueError(f"{source}: no ses01 IDs.")
    return d.sort_index()


def read_alff(path, maps):
    summary = path / "alff_4s156_long.tsv"
    files = [path] if path.is_file() else ([summary] if summary.is_file() else sorted(path.rglob("roi_local_metrics.tsv")))
    if not files:
        raise ValueError(f"No ALFF ROI tables under {path}")
    cols = [ID, "session", "run_id", ROI, "roi_name", "zALFF", "n_valid_voxels", "coverage_fraction"]
    d = pd.concat([pd.read_csv(p, sep="\t", usecols=cols, encoding="utf-8-sig",
                               dtype={ID: str, "run_id": str, "session": str}) for p in files], ignore_index=True)
    ses = d.session.map(key).str.extract(r"^(?:ses-?)?(\d+)$", expand=False)
    if ses.isna().any():
        raise ValueError("Invalid or missing ALFF session.")
    d = d.loc[ses.astype(int).eq(1)].copy()
    d[ID] = d[ID].map(patient)
    d["run_id"] = d.run_id.str.strip()
    if d.empty or d[ID].isna().any() or d.run_id.fillna("").eq("").any():
        raise ValueError("Missing ALFF ses01 runs or inconsistent subject/session/run labels.")
    d[ROI] = pd.to_numeric(d[ROI], errors="raise")
    if not d[ROI].isin(LABELS).all() or d.duplicated([ID, "run_id", ROI]).any():
        raise ValueError("ALFF requires unique subject/run/ROI rows, ROI labels 1-156.")
    d[ROI] = d[ROI].astype(int)
    if not d.roi_name.fillna("").str.strip().eq(d[ROI].map(maps.label)).all():
        raise ValueError("ALFF ROI labels/names disagree with 4S156.")
    for col in cols[-3:]:
        d[col] = pd.to_numeric(d[col], errors="raise").astype(float)
    return d, files


def clinical(a):
    opts = dict(header=None, skiprows=a.clinical_header_row - 1, dtype=str, keep_default_na=False)
    if a.clinical_file.suffix.lower() in (".xlsx", ".xlsm"):
        raw = pd.read_excel(a.clinical_file, sheet_name=a.clinical_sheet or 0, engine="openpyxl", **opts)
    else:
        raw = pd.read_csv(a.clinical_file, sep="\t" if a.clinical_file.suffix.lower() == ".tsv" else ",",
                          encoding="utf-8-sig", **opts)
    names = [str(s).strip() for s in raw.iloc[0]]
    def header(s):
        return re.sub(r"[\s_\-]+", "", key(s))

    def find(override, aliases, required=True):
        choices = [header(override)] if override else [header(s) for s in aliases]
        hits = [i for i, name in enumerate(names) if header(name) in choices]
        if not hits and not required and not override:
            return None
        if len(hits) != 1:
            raise ValueError(f"Expected a unique column for {override or aliases}. Headers: {names}")
        return hits[0]

    fields = {
        ID: find(a.id_column, ["ID", "subject_id", "patient_id", "participant_id", "selected_id", "被试编号"]),
        "mrs": find(a.mrs_column, ["mRS", "baseline_mrs", "a_mrs", "入院mRS", "基线mRS"]),
        "mrs_3m": find(a.mrs3_column, ["mRS_3m", "m3_mrs", "3m_mrs", "3月mRS", "mRS3月", "3个月mRS",
                                     "mRS3个月", "90d_mrs", "mrs90d"]),
        "group": find(a.group_column, ["组别", "group", "分组"], bool(a.include_group)),
    }
    indices = [v for v in fields.values() if v is not None]
    if len(indices) != len(set(indices)):
        raise ValueError("Clinical columns must be distinct.")
    d = pd.DataFrame({k: raw.iloc[1:, v].map(key) for k, v in fields.items() if v is not None})
    if "group" not in d:
        d["group"] = ""
    d = d.loc[~d[ID].isin(EMPTY)].copy()
    d[ID] = d[ID].map(patient)
    d = unique_index(d, a.clinical_file)
    d["group"] = d.group.str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
    for col in ("mrs", "mrs_3m"):
        values = pd.to_numeric(d[col], errors="coerce").astype(float)
        good = values.isin(range(7))
        d[col + "_status"] = np.where(good, "valid", np.where(d[col].isin(EMPTY), "missing", "invalid"))
        d[col] = values.where(good)
    d["has_clinical_row"] = True
    return d, {k: names[v] if v is not None else None for k, v in fields.items()}


def group_labels(clinical_data, include):
    group_filter = [key(g) for g in include] if include else []
    controls = {"hc", "control", "healthy control", "healthy", "健康对照", "健康人", "正常对照"}
    patient_labels = {"pat", "patient", "stroke", "患者", "卒中", "卒中患者", "患者组"}
    labels = set(clinical_data.group.dropna()) - EMPTY
    if not group_filter and labels & controls:
        if not labels & patient_labels or labels - controls - patient_labels:
            raise ValueError(f"Mixed clinical groups {sorted(labels)}. Set --include-group to the patient label(s).")
        group_filter = sorted(labels & patient_labels)
    if group_filter and not set(group_filter).issubset(labels):
        raise ValueError(f"Unknown --include-group. Observed labels: {sorted(labels)}")
    if not group_filter and len(labels) > 1:
        print(f"WARNING: all group labels included {sorted(labels)}. If controls are present, set --include-group.",
              file=sys.stderr)
    return group_filter
