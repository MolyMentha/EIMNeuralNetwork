"""Validate the width sweep and emit an apply_patch patch for Table 7."""
import csv
import json
from pathlib import Path
import re
import hashlib
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/nonlinear_width_sweep"
PAPER=ROOT/"paper/main.tex"


def sci(v):
    mantissa,exp=f"{float(v):.3e}".split("e")
    return "$"+mantissa+r"\!\times\!10^{"+str(int(exp))+"}$"


def main():
    done=json.loads((OUT/"completion.json").read_text())
    assert done["complete_verified"] and done["rows"]==315
    protocol=json.loads((OUT/"protocol.json").read_text())
    with (OUT/"summary.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    lookup={(int(r["n"]),float(r["alpha"]),r["method"]):r for r in rows}
    assert len(lookup)==45
    for n in (40,80,120,160):
        for a in (1,10,50):
            for s in range(1,11):
                p=OUT/f"n{n}_a{a}_s{s}.csv"
                seal=json.loads(p.with_suffix(".json").read_text())
                assert hashlib.sha256(p.read_bytes()).hexdigest()==seal["sha256"]
                assert seal["epochs"]==3000 and seal["lbfgs_max_iter"]==300
                assert seal["core_sha256"]==protocol["core_sha256"]
                assert (seal["n"],seal["alpha"],seal["seed"])==(n,a,s)
    lines=[r"\begin{table}[!htbp]",r"\centering\footnotesize",
      r"\caption{Two-dimensional nonlinear diffusion: relative $L^2$ and $H^1$-seminorm errors as the number $n$ of real linear trial directions increases ($55^2$ collocation and $65^2$ evaluation points). EIM uses the original seed-$4$ path. CauchyNN results are medians over ten seeds, with $3{,}000$ Adam epochs and up to $300$ additional L-BFGS steps.}",
      r"\label{tab:nonlinear-diff}\label{tab:rfm-comparison}\label{tab:pde-diagnostics}",
      r"\setlength{\tabcolsep}{3pt}",r"\begin{tabular}{@{}rlrrrrrr@{}}",r"\toprule",
      r"& & \multicolumn{2}{c}{$\alpha=1$} & \multicolumn{2}{c}{$\alpha=10$} & \multicolumn{2}{c}{$\alpha=50$}\\",
      r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
      r"$n$ & Method & Rel.\ $L^2$ & Rel.\ $H^1$ & Rel.\ $L^2$ & Rel.\ $H^1$ & Rel.\ $L^2$ & Rel.\ $H^1$\\",
      r"\midrule"]
    methods=(("eim","EIM"),("cauchynn_pinn_adam","CauchyNN (Adam)"),
             ("cauchynn_pinn_lbfgs","CauchyNN (Adam+L-BFGS)"))
    for n in (40,80,120,160,200):
        if n!=40:lines.append(r"\midrule")
        for i,(method,label) in enumerate(methods):
            values=[lookup[n,a,method][metric] for a in (1.,10.,50.)
                    for metric in ("relL2_median","relH1semi_median")]
            lead=rf"\multirow{{3}}{{*}}{{{n}}}" if i==0 else ""
            lines.append(" & ".join([lead,label]+[sci(v) for v in values])+r"\\")
    lines += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    new="\n".join(lines)
    text=PAPER.read_text(encoding="utf-8")
    match=re.search(r"\\begin\{table\}\[!htbp\]\s*\\centering(?:\\small|\\footnotesize)\s*\\caption\{Two-dimensional nonlinear diffusion.*?\\end\{table\}",text,re.S)
    assert match and r"\label{tab:nonlinear-diff}" in match.group()
    if "--verify" in sys.argv:
        assert match.group()==new,"Manuscript table does not match the sealed statistics"
        print("Verified 120 model seals, 45 summary groups and all 90 table error cells.")
        return
    print("*** Begin Patch\n*** Update File: "+PAPER.as_posix()+"\n@@")
    print("\n".join("-"+s for s in match.group().splitlines()))
    print("\n".join("+"+s for s in new.splitlines()))
    print("*** End Patch")


if __name__=="__main__":main()
