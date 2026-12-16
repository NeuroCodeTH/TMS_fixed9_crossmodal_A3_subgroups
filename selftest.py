"""Launch the runner on synthetic inputs in a temporary directory. No patient data needed."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import tms_inputs as t
import reference
import spatial
from scipy.spatial.distance import cdist


def main():
    rng = np.random.default_rng(36)
    maps = reference.load()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = root / "TMS_FDC_NT"
        out = root / "test_results"
        (base / "4S156").mkdir(parents=True)
        alff = root / "TMS_ses01_ALFF/4S156"
        alff.mkdir(parents=True)
        n = 18
        x = rng.normal(size=(n, 156))
        x[14] = 1  # fails FDC QC
        data = pd.DataFrame(x, columns=t.FDC_COLS)
        data["subject_id"] = [f"sub-TMS{i:03d}ses01" for i in range(1, n + 1)]
        second = data.iloc[[0]].copy()
        second["subject_id"] = "sub-TMS001ses02"
        pd.concat([data, second]).to_csv(base / "4S156/FDC_signed_mean_QC_4S156.csv", index=False)
        # 1-6 both, 7-11 baseline only, 12-13 follow-up only, 14 invalid, 15-18 excluded.
        info = pd.DataFrame({"ID": list(range(1, n + 1)), "组别": ["PAT"] * 16 + ["HC", "PAT"],
                             "mRS": [0, 1, 2, 3, 4, 5, 1, 3, 2, 0, 6, "", "", 99, 1, 2, 2, 1],
                             "mRS_3m": [0, 1, 1, 3, 3, 6, "", "", "", "", "", 2, 4, "失访", 3, 2, 1, 0]})
        info.sample(frac=1, random_state=14).to_excel(base / "TMS_INFO.xlsx", index=False)
        series = []
        for i in range(1, n):  # patient 18 lacks an ALFF scan
            for r in range(2 if i == 2 else 1):
                z = rng.normal(size=156) + maps.risk_map_z.fillna(0).values * (i / 20) + abs(x[i-1]) * .8
                series.append(pd.DataFrame({"subject_id": f"TMS{i}", "session": "ses01", "run_id": f"run-{r}",
                                            "roi_label": t.LABELS, "roi_name": maps.label.values,
                                            "ALFF": z * (2 + i / 20) + 30, "zALFF": z,
                                            "coverage_fraction": 1., "n_valid_voxels": 0 if i == 16 else 20}))
        series[0].loc[series[0].roi_label == 5, "zALFF"] = np.nan
        series[1].loc[series[1].roi_label == 10, "n_valid_voxels"] = 0
        extra = series[0].copy()
        extra["session"] = "ses02"
        long = pd.concat(series + [extra], ignore_index=True)
        long.sample(frac=1, random_state=1).to_csv(alff / "alff_4s156_long.tsv", sep="\t", index=False)
        cmd = [sys.executable, "-B", str(reference.HERE / "run_crossmodal.py"), "--root", str(root),
               "--out-dir", str(out)]
        subprocess.run(cmd, check=True, cwd=root)
        stats = pd.read_csv(out / "analysis_summary.csv")
        people = pd.read_csv(out / "patient_scores.csv").set_index(t.ID)
        assert stats.n.tolist() == [14]*3 + [5]*3 + [8]*3 + [11]*3
        assert stats.status.eq("ok").all()
        assert stats.p_holm_all_3.notna().sum() == 3
        assert people.loc["TMS001", "n_shared"] == 151
        assert people.loc["TMS002", "n_runs_passing"] == 2 and people.loc["TMS002", "n_shared"] == 151
        assert people.loc["TMS014", "mrs_status"] == "invalid"
        assert people.loc["TMS017", "pair_status"] == "outside_group"
        assert people.loc["TMS018", "pair_status"] == "no_zalff"
        assert stats.loc[2, "n_common_rois"] == 150
        assert stats.loc[2, "p_identity_perm"] < 0.01
        assert stats.loc[2, "p_primary"] < 0.01
        assert people.within_p_spatial.notna().sum() == 14
        assert (people.within_q_bh.dropna() >= people.within_p_spatial.dropna() - 1e-12).all()
        # Independent recomputation from the original synthetic arrays on paired ROIs.
        weights = maps.risk_map_z.to_numpy()
        d_fdc, d_z, sim_fdc, sim_z, rr = [], [], [], [], []
        common = np.isfinite(weights)
        common[[4, 9]] = False
        def std(v):
            return (v - np.mean(v)) / np.std(v, ddof=1)
        for i in range(1, 15):
            keep = np.isfinite(weights)
            if i in (1, 2):
                keep[4 if i == 1 else 9] = False
            w = weights[keep]
            delta = np.maximum(w, 0)/w[w>0].sum() + np.minimum(w, 0)/abs(w[w<0].sum())
            a = abs(x[i-1, keep])
            b = np.mean([std(r.zALFF.to_numpy()[keep]) for r in series if r.subject_id.iloc[0] == f"TMS{i}"], axis=0)
            d_fdc.append(delta @ std(a))
            d_z.append(delta @ std(b))
            sim_fdc.append(pearsonr(a, w).statistic)
            sim_z.append(pearsonr(b, w).statistic)
            rr.append(pearsonr(a[common[keep]], b[common[keep]]).statistic)
        np.testing.assert_allclose(stats.estimate[:3], [pearsonr(d_fdc, d_z).statistic,
                                   pearsonr(sim_fdc, sim_z).statistic, np.tanh(np.arctanh(rr).mean())], atol=1e-12)
        np.testing.assert_allclose(stats.spearman_rho[:2], [spearmanr(d_fdc,d_z).statistic,
                                   spearmanr(sim_fdc,sim_z).statistic], atol=1e-12)
        # Validate singleton MSR on held-out maps: common transform preserves between-patient
        # covariance, each block's mean, and each block's unnormalized Moran quadratic form.
        g = maps.loc[common]
        basis = spatial.moran_basis(g)
        v = rng.normal(size=(3, len(g)))
        signs = rng.choice([-1,1], size=basis.shape[1])
        surrogate = v + ((v @ basis) * (signs-1)) @ basis.T
        np.testing.assert_allclose(v @ v.T, surrogate @ surrogate.T, atol=1e-10)
        for block in g.block.unique():
            ix = g.block.eq(block).to_numpy()
            xyz = g.loc[ix, reference.COORDS].to_numpy()
            dist = cdist(xyz, xyz)
            np.fill_diagonal(dist, np.inf)
            a, b = v[:, ix], surrogate[:, ix]
            np.testing.assert_allclose(a.mean(axis=1), b.mean(axis=1), atol=1e-12)
            a = a - a.mean(axis=1, keepdims=True)
            b = b - b.mean(axis=1, keepdims=True)
            np.testing.assert_allclose(a @ (1/dist) @ a.T, b @ (1/dist) @ b.T, atol=1e-10)
        # Direct, per-run TSV discovery, no clinical file, too few common ROIs.
        sub = root / "per_run"
        for j, run in enumerate(series[:6]):
            target = sub / str(j)
            target.mkdir(parents=True)
            run.to_csv(target / "roi_local_metrics.tsv", sep="\t", index=False)
        more = root / "second_test"
        subprocess.run(cmd[:-2] + ["--out-dir", str(more), "--no-clinical", "--alff-input", str(sub),
                       "--min-common-rois", "152", "--permutations", "199"], check=True, cwd=root)
        second = pd.read_csv(more / "analysis_summary.csv")
        assert len(second) == 3 and second.status.iloc[2] == "too_few_common_rois"
        assert second.n.eq(5).all()
        print("PASS: synthetic pairing, three estimates, repeat scans, exclusions, subgroup counts, MSR and masks.")


if __name__ == "__main__":
    main()
