"""Audit and plot the paired KM pole-selection experiment (NumPy/SciPy/Matplotlib)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

SEEDS = tuple(range(2028, 2038))
WIDTHS = (0, 5, 10, 20, 40, 60, 80, 100)
METHODS = ("Randomized EIM", "RFM")
METRICS = {"relL2": "Displacement $L^2$", "relH1": "Displacement $H^1$",
           "relStress": "Stress tensor $L^2$", "relHoopL2": "Hoop stress (near hole)",
           "relHoopMax": "Max hoop-stress discrepancy (near hole)",
           "relH1Semi": "Displacement $H^1$ seminorm",
           "relEnergy": "Elastic energy norm", "relVonMises": "von Mises stress",
           "boundaryTrain": "Weighted training boundary residual",
           "boundaryTest": "Weighted held-out boundary residual"}
ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("D:/Matlab Files/EINN/PlateHole_KM_RandomizedEIM")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit(d, lookup):
    raw = d / "raw.csv"
    meta = loadmat(d / "protocol.mat", variable_names=["seeds", "nList", "refFile", "baseFile"])
    np.testing.assert_array_equal(meta["seeds"].ravel(), SEEDS)
    np.testing.assert_array_equal(meta["nList"].ravel(), WIDTHS)
    replayed, checks = [], 0
    different = {}
    for seed in SEEDS:
        a = loadmat(d / f"seed_{seed}.mat", squeeze_me=True, variable_names=[
            "z", "shared", "edges", "eimIds", "randIds", "pivotIds", "scores",
            "replayed", "coeffs", "seed"])
        assert a["seed"] == seed
        if a["replayed"]:
            replayed.append(seed)
        pool, z = a["shared"], a["z"]
        assert len(pool) == np.unique(pool).size == 338350
        assert len(z) == np.unique(z).size == 2464
        assert np.all((abs(pool) < .2) | (abs(pool.real) > 1) | (abs(pool.imag) > 1))
        np.testing.assert_array_equal(np.diff(a["edges"]), np.arange(1, 101)**2)
        ids = np.c_[a["eimIds"], a["randIds"]] - 1
        assert all(len(np.unique(ids[:, m])) == 100 for m in range(2))
        assert np.all(ids >= a["edges"][:-1,None]) and np.all(ids < a["edges"][1:,None])
        assert ids[0,0] == ids[0,1]
        piv = a["pivotIds"] - 1
        assert len(np.unique(piv)) == 100 and np.all((piv >= 0) & (piv < len(z)))
        different[str(seed)] = int(sum(ids[:,0] != ids[:,1]))
        # Independent raw-atom interpolation (not the residual-basis update).
        # Test the initial well-conditioned stages for every seed.
        for k in range(8):
            j = np.arange(a["edges"][k], a["edges"][k+1])
            v = 1 / (z[:, None] - pool[j])
            if k:
                A = 1 / (z[:, None] - pool[ids[:k,0]])
                v -= A @ np.linalg.solve(A[piv[:k]], v[piv[:k]])
            p, col = np.unravel_index(np.argmax(abs(v)), v.shape)
            assert j[col] == ids[k,0] and p == piv[k]
            np.testing.assert_allclose(abs(v[p,col]), a["scores"][k], rtol=2e-9)
            checks += 1
        for j, n in enumerate(WIDTHS):
            for m, name in enumerate(METHODS):
                r = lookup[(seed, name, n)]
                expected = 4*(78+n)
                assert int(r["realCoefficients"]) == expected and int(r["scalarModes"]) == 78+n
                c = a["coeffs"][j,m]
                assert c.shape == (expected,) and np.isfinite(c).all()
                assert all(np.isfinite(x := float(r[key])) and x >= 0 for key in METRICS)
            if n == 0:
                np.testing.assert_array_equal(a["coeffs"][j,0], a["coeffs"][j,1])
                assert all(lookup[(seed,METHODS[0],n)][key] ==
                           lookup[(seed,METHODS[1],n)][key] for key in METRICS)
    assert replayed == list(range(2028, 2033)), replayed
    previous = d.parent/"stabilized_eim_plate_hole_full_boundary_enriched"/"plate_hole_errors.csv"
    with previous.open(newline="",encoding="utf-8-sig") as f:
        changes = []
        for r in csv.DictReader(f):
            if r["selector"] == "Standard EIM" and r["backbone"] == "P71_L6":
                key = (int(r["seed"]),METHODS[0],int(r["n"]))
                q = lookup[key]
                changes.extend(abs(float(r[m])-float(q[m])) for m in
                               ("relL2","relH1","relStress","relHoopL2"))
    assert len(changes)==5*len(WIDTHS)*4 and max(changes)<1e-8
    return {
        "complete_verified": True, "seeds": SEEDS, "pole_counts": WIDTHS,
        "rows": len(lookup), "reference": {"dofs": 99396, "elements": 10928,
            "quadrature_points": 76496, "file": str(meta["refFile"][0]),
            "sha256": sha(Path(meta["refFile"][0]))},
        "base_archive_sha256": sha(Path(meta["baseFile"][0])),
        "pools": "338350 exterior complex poles per seed, same saved k^2 batch per method at each step",
        "n_candidate_sites": 2464, "reference_fit": False,
        "real_coefficients": "4*(78+n)", "ridge": 1e-12,
        "reference_eim_replays": replayed, "independent_first_eight_greedy_checks": checks,
        "previous_eim_metric_comparisons": len(changes),
        "previous_eim_max_abs_metric_difference": max(changes),
        "previous_run_errors_sha256": sha(previous),
        "rounds_with_different_selected_poles": different,
        "sha256": {p.name: sha(p) for p in [raw, d/"protocol.mat", *sorted(d.glob("seed_*.mat"))]},
        "source_sha256": {p.name: sha(p) for p in [
            Path(__file__), Path(__file__).with_name("compare_km_randomized_eim_rfm.m"),
            Path(__file__).with_name("plate_hole_measure.m"), Path(__file__).with_name("plate_hole_eval_fields.m"),
            *[SOURCE/name for name in ("sample_holomorphic_candidate_poles.m",
              "assemble_km_boundary_matrix.m","make_fixed_holomorphic_basis.m",
              "solve_km_boundary_lsq.m","compute_km_errors_against_fem.m")]]}}


def summarize(lookup):
    # Descriptive paired bootstrap; no independent-seed bootstrap for n=0.
    draws = np.random.default_rng(20261204).integers(0, len(SEEDS), size=(10000,len(SEEDS)))
    summary, pairs = [], []
    def vals(m,n,k):
        return np.array([float(lookup[s,m,n][k]) for s in SEEDS])
    for n in WIDTHS:
        for key in METRICS:
            a, b = [vals(m,n,key) for m in METHODS]
            for m, v in zip(METHODS, (a,b)):
                p25,med,p75 = np.quantile(v,[.25,.5,.75])
                summary.append(dict(n=n, real_coefficients=4*(78+n), method=m, metric=key,
                                    mean=v.mean(), std=v.std(ddof=1), median=med, q25=p25, q75=p75,
                                    minimum=v.min(), maximum=v.max()))
            ratio = a/b
            low,hi = np.quantile(np.median(ratio[draws],axis=1),[.025,.975])
            equal = np.isclose(a,b,rtol=1e-10,atol=1e-15)
            pairs.append(dict(n=n,metric=key,eim_wins=int(((a<b)&~equal).sum()),
                              rfm_wins=int(((b<a)&~equal).sum()),ties=int(equal.sum()),
                              eim_over_rfm_paired_median=np.median(ratio),
                              bootstrap_lo=low,bootstrap_hi=hi,
                              ratio_of_medians=np.median(a)/np.median(b)))
    return summary,pairs


def plot(d, rows):
    fig,axes = plt.subplots(2,2,figsize=(8.0,5.3),layout="constrained")
    for ax, (k,label),letter in zip(axes.flat,list(METRICS.items())[:4],"abcd"):
        for name,marker,color,pale in zip(METHODS,("o","s"),
                ("#006a99","#c14d17"),("#e0eff5","#f8e6dc")):
            rows_m = [x for x in rows if x["metric"]==k and x["method"]==name]
            x = [x["n"] for x in rows_m]
            ax.fill_between(x,[x["q25"] for x in rows_m],[x["q75"] for x in rows_m],
                            color=pale,linewidth=0)
            draw = ax.plot if k=="relHoopL2" else ax.semilogy
            draw(x,[x["median"] for x in rows_m], color=color, marker=marker,
                 label=name,ms=4,lw=1.5,ls="--" if name=="RFM" else "-")
        ax.set(title=f"({letter}) {label}", xlabel="Selected poles $n$",
               ylabel="Relative P3 AFEM error", xticks=np.arange(0,101,20))
        if k=="relHoopL2":
            # Do not magnify changes of only a few parts per million into
            # visually large method gaps on an autoscaled vertical axis.
            ax.set(ylim=(.032,.0328),yticks=(.032,.0324,.0328))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=2))
        ax.grid(axis="y",which="major",color="0.9")
        ax.legend(frameon=False,fontsize=8)
    fig.savefig(d/"plate_km_error_vs_n.png",dpi=190)
    fig.savefig(d/"plate_km_error_vs_n.eps")
    plt.close(fig)


def main(d):
    with (d/"raw.csv").open(newline="",encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    lookup = {(int(r["seed"]),r["method"],int(r["n"])):r for r in rows}
    assert len(rows)==len(lookup)==160
    assert set(lookup)=={(s,m,n) for s in SEEDS for m in METHODS for n in WIDTHS}
    evidence = audit(d,lookup)
    summary,pairs = summarize(lookup)
    write(d/"summary.csv",summary)
    write(d/"paired_ratios.csv",pairs)
    plot(d,summary)
    (d/"audit.json").write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding="utf-8")
    for r in pairs:
        if r["n"] in (20,60,100) and r["metric"] in ("relL2","relH1","relStress","relHoopL2"):
            print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path,nargs="?",default=ROOT/"results/plate_km_randomized_eim_vs_rfm")
    with threadpool_limits(limits=2):
        main(ap.parse_args().output)
