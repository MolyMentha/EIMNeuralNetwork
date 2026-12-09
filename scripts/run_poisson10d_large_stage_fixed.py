"""Extend the existing fixed-tensor standard EIM baselines to matched widths."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from run_poisson10d_10param import ROOT, TENSORS, WIDTHS, SELECT_N, FIT_N, TEST_N, run, csv_write, sha

BASE = ROOT / "results/poisson10d_10param"
NEW_WIDTHS = WIDTHS + (100, 120, 160, 200, 240)


def main(out):
    old = json.loads((BASE / "audit.json").read_text(encoding="utf-8"))
    assert old["complete_verified"]
    out.mkdir(parents=True, exist_ok=False)
    rows, steps, mem = [], [], []
    for name in TENSORS:
        dictionary = f"{name}_dictionary.npy"
        assert sha(BASE / dictionary) == old["sha256"][dictionary]
        shutil.copyfile(BASE / dictionary, out / dictionary)
        r, s, m = run((name, 0, out, NEW_WIDTHS, SELECT_N, FIT_N, TEST_N))
        key = f"{name}_0.npz"
        assert sha(BASE / key) == old["sha256"][key]
        n0 = max(WIDTHS)
        with np.load(BASE / key) as before, np.load(out / key) as after:
            for field in ("data", "aux"):
                np.testing.assert_array_equal(before[field], after[field][:n0])
            np.testing.assert_array_equal(before["nodes"], after["nodes"][:n0, :n0])
        rows.extend(r)
        steps.extend(s)
        mem.append(m)
    for name, items in (("raw.csv", rows), ("steps.csv", steps), ("memory.csv", mem)):
        csv_write(out / name, items)
    proof = dict(complete_verified=True, same_old_prefix_through_n=max(WIDTHS),
                 old_audit_sha256=sha(BASE / "audit.json"),
                 source_sha256=sha(Path(__file__)),
                 core_10p_sha256=sha(Path(__file__).with_name("run_poisson10d_10param.py")),
                 core_eim_sha256=sha(Path(__file__).with_name("run_poisson10d_seim.py")),
                 sha256={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out / "audit.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/poisson10d_large_stage/fixed")
    main(p.parse_args().output)
