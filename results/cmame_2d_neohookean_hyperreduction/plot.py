"""Generate publication-quality 3-panel figure for the 2D Neo-Hookean perforated-plate HROM benchmark."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from run import (
    build_perforated_plate_q1,
    precompute_geometry,
    N_REF,
    DN_DXI,
    DN_DETA,
)

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
NODES = json.loads((HERE / "nodes.json").read_text(encoding="utf-8"))


def compute_elem_cauchy_von_mises(u_full, coords, elems, dN_dX, lam, mu):
    """Element-averaged plane-strain Cauchy von Mises stress."""
    E = len(elems)
    ue = u_full[np.column_stack([2 * elems[:, 0], 2 * elems[:, 0] + 1,
                                 2 * elems[:, 1], 2 * elems[:, 1] + 1,
                                 2 * elems[:, 2], 2 * elems[:, 2] + 1,
                                 2 * elems[:, 3], 2 * elems[:, 3] + 1])].reshape(E, 4, 2)
    F = np.einsum("eai,eqaJ->eqiJ", ue, dN_dX)
    F[:, :, 0, 0] += 1.0
    F[:, :, 1, 1] += 1.0
    J = F[:, :, 0, 0] * F[:, :, 1, 1] - F[:, :, 0, 1] * F[:, :, 1, 0]
    # Plane-strain Cauchy stress: sigma = (mu/J)*(F F^T - I) + (lam * ln J / J) * I
    # Out-of-plane sigma_zz = (lam * ln J) / J
    B_mat = np.einsum("eqiK,eqjK->eqij", F, F)
    lnJ = np.log(J)
    invJ = 1.0 / J
    sxx = invJ * (mu * (B_mat[:, :, 0, 0] - 1.0) + lam * lnJ)
    syy = invJ * (mu * (B_mat[:, :, 1, 1] - 1.0) + lam * lnJ)
    sxy = invJ * (mu * B_mat[:, :, 0, 1])
    szz = invJ * (lam * lnJ)
    vm = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * sxy ** 2)
    return np.mean(vm, axis=1)


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8,
    })

    E_mod, nu = P["young_modulus"], P["poisson_ratio"]
    mu = E_mod / (2.0 * (1.0 + nu))
    lam = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    coords, elems, _, free_dofs = build_perforated_plate_q1(
        P["mesh_nr"], P["mesh_nt"], P["hole_radius"], P["half_width"]
    )
    dN_dX, _, edofs = precompute_geometry(coords, elems)

    # Pick the held-out test case with the largest deformation for visual clarity
    d0 = np.load(HERE / f"seed_{P['training_seeds'][0]}.npz")
    truth = d0["truth"]
    max_idx = int(np.argmax(np.max(np.abs(truth), axis=1)))
    u_full = np.zeros(2 * len(coords))
    u_full[free_dofs] = truth[max_idx]
    def_coords = coords + u_full.reshape(-1, 2)
    vm_elem = compute_elem_cauchy_von_mises(u_full, coords, elems, dN_dX, lam, mu)

    # Active element patch for Q-DEIM + guard at n=48, seed 301
    rr48 = NODES[str(P["training_seeds"][0])]["48"]["qdeim_guarded"]["rows"]
    global_to_free = {int(g): i for i, g in enumerate(free_dofs)}
    rr_set = set(rr48)
    act_elems = [e for e in range(len(elems)) if any(global_to_free.get(int(g), -1) in rr_set for g in edofs[e])]
    samp_nodes = sorted(set(int(free_dofs[fd] // 2) for fd in rr48))

    # Load summary & per-seed data for IQR bands
    with (HERE / "operators.csv").open(encoding="utf-8") as f:
        ops = list(csv.DictReader(f))
    with (HERE / "raw.csv").open(encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    with (HERE / "pod.csv").open(encoding="utf-8") as f:
        pod = list(csv.DictReader(f))

    ranks = P["collateral_ranks"]
    seeds = P["training_seeds"]

    pod_l2 = [np.sqrt(np.mean([float(r["l2_err"]) ** 2 for r in pod if int(r["seed"]) == s])) for s in seeds]
    pod_med = float(np.median(pod_l2))

    styles = {
        "standard":      ("Standard EIM",      "#444444", "o", "--"),
        "post":          ("Post-S-EIM",        "#1f77b4", "s", "-"),
        "stage":         ("Stage-S-EIM",       "#d62728", "^", "-"),
        "qdeim":         ("Q-DEIM",            "#ff7f0e", "D", ":"),
        "qdeim_guarded": ("Q-DEIM + exchange", "#2ca02c", "v", "-."),
    }

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.65), constrained_layout=True)

    # Panel (a): Deformed plate + Cauchy von Mises + active elements
    ax = axes[0]
    verts_def = def_coords[elems]
    pc = PolyCollection(verts_def, array=vm_elem, cmap="viridis", edgecolors="none", linewidth=0.0)
    ax.add_collection(pc)
    # Highlight active hyper-reduction elements on deformed mesh
    pc_act = PolyCollection(def_coords[elems[act_elems]], facecolors="none", edgecolors="#ffffff", linewidth=0.65, alpha=0.95)
    ax.add_collection(pc_act)
    # Undeformed outer boundary & hole outline
    sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    ax.plot(sq[:, 0], sq[:, 1], "--", color="#888888", lw=0.8, label="Undeformed")
    th = np.linspace(0, 2 * np.pi, 120)
    ax.plot(0.2 * np.cos(th), 0.2 * np.sin(th), "--", color="#888888", lw=0.8)
    # Sampled nodes
    ax.scatter(def_coords[samp_nodes, 0], def_coords[samp_nodes, 1], s=10, c="#ff2a2a", edgecolors="black", linewidths=0.35, zorder=5, label=f"Sampled DOFs ($n=48$)")
    cbar = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"Cauchy $\sigma_{\mathrm{vM}}$", fontsize=8.5)
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 1.15)
    ax.set_ylim(-1.12, 1.24)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(f"(a) Deformed plate & {len(act_elems)}/{len(elems)} active elems")
    ax.legend(loc="lower right", frameon=True, framealpha=0.88, handlelength=1.4, fontsize=7.2)

    # Panel (b): Collateral Lebesgue constant vs n
    ax = axes[1]
    for m, (lab, col, mk, ls) in styles.items():
        meds, q25, q75 = [], [], []
        for n in ranks:
            vals = [float(r["lambda_cand"]) for r in ops if int(r["rank"]) == n and r["method"] == m]
            meds.append(np.median(vals))
            q25.append(np.percentile(vals, 25))
            q75.append(np.percentile(vals, 75))
        ax.plot(ranks, meds, color=col, marker=mk, linestyle=ls, lw=1.5, ms=4.5, label=lab)
        ax.fill_between(ranks, q25, q75, color=col, alpha=0.11)
    ax.set_xticks(ranks)
    ax.set_xlabel("Collateral rank $n$")
    ax.set_ylabel(r"Collateral $\widetilde\Lambda_n(\Xi)$")
    ax.set_title("(b) Nonlinear-force Lebesgue constant")
    ax.grid(True, alpha=0.28, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, ncol=1)

    # Panel (c): Clean relative L2 displacement RMS error vs n
    ax = axes[2]
    for m, (lab, col, mk, ls) in styles.items():
        meds, q25, q75 = [], [], []
        for n in ranks:
            vals = []
            for s in seeds:
                sub = [float(r["l2_err"]) for r in raw if int(r["seed"]) == s and int(r["rank"]) == n and r["method"] == m and int(r["noise"]) == 0 and int(r["converged"]) == 1]
                vals.append(np.sqrt(np.mean(np.square(sub))))
            meds.append(np.median(vals))
            q25.append(np.percentile(vals, 25))
            q75.append(np.percentile(vals, 75))
        ax.semilogy(ranks, meds, color=col, marker=mk, linestyle=ls, lw=1.5, ms=4.5, label=lab)
        ax.fill_between(ranks, q25, q75, color=col, alpha=0.10)
    ax.axhline(pod_med, color="black", linestyle=":", lw=1.2, label="Full-assembly POD")
    ax.set_xticks(ranks)
    ax.set_xlabel("Collateral rank $n$")
    ax.set_ylabel(r"Clean relative $L^2$ error (RMS)")
    ax.set_title("(c) Hyper-reduced displacement error")
    ax.grid(True, which="both", alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.4)

    out_pdf = HERE / "neohookean_plate_hrom.pdf"
    out_png = HERE / "neohookean_plate_hrom.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=220)
    # Copy PDF to versions/cmame
    cmame_pdf = HERE.parent.parent / "versions" / "cmame" / "neohookean_plate_hrom.pdf"
    fig.savefig(cmame_pdf, dpi=300)
    print(f"Saved {out_pdf} and {cmame_pdf}")


if __name__ == "__main__":
    main()
