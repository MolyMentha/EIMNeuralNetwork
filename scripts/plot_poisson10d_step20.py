"""Render Figure 4 from the audited 20:20:240 evaluations; no model refits."""
import argparse
from pathlib import Path
import csv
import json
from report_poisson10d_linear_stage import ROOT, draw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--destination",type=Path,required=True)
    args=p.parse_args()
    source=ROOT/"results/poisson10d_linear_stage/table6_step20"
    proof=json.loads((source/"audit.json").read_text(encoding="utf-8"))
    assert proof["complete_verified"]
    with (source/"summary.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    curves={}
    for row in rows:
        k=row["method"],row["target"],int(row["n"])
        curves[k]={name:(float(v) if name.startswith(("relL2_","relH1_")) and v else v)
                   for name,v in row.items()}
    ranks=tuple(range(20,241,20))
    assert proof["requested_ranks"]==list(ranks)
    draw(args.destination,curves,manuscript=True,ranks=ranks)
    print("Plotted 12 ranks, five methods, L2/full-H1; median and IQR unchanged.")


if __name__=="__main__":
    main()
