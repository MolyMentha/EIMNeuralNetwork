"""Evaluate disjoint n=160 jobs ahead of the primary sequential runner.

Stop before the primary reaches n=120, leaving a full width block as a guard
against job overlap. Budgets, core implementation and RNG seeds are unchanged.
"""
import json
import argparse
import numpy as np
import torch
import extend_nonlinear_widths as sweep


def main(width=160,guard=120,guard_seed=0):
    core=sweep.core
    torch.set_num_threads(2)
    x=torch.as_tensor(core.make_interior_grid(55),device=core.DEVICE,dtype=torch.float64)
    ev=torch.as_tensor(core.make_interior_grid(65),device=core.DEVICE,dtype=torch.float64)
    px,pe=core.phi_unit_square(x),core.phi_unit_square(ev)
    for a in sweep.ALPHAS:
        _,_,_,f=core.exact_nonlinear_diffusion(x,a)
        for s in sweep.SEEDS:
            progress=json.loads((sweep.OUT/"progress.json").read_text())
            stop=progress["n"]>guard
            if progress["n"]==guard:
                stop=guard_seed==0 or progress["alpha"]>1 or progress["seed"]>=guard_seed
            if stop:
                print(f"Guard reached: primary now at n>={guard}. Tail worker stops.",flush=True)
                return
            p=sweep.OUT/f"n{width}_a{int(a)}_s{s}.csv"
            seal=p.with_suffix(".json")
            if p.exists():
                assert seal.exists() and json.loads(seal.read_text())["sha256"]==sweep.sha(p)
                continue
            rows=core.train_one(a,width,s,x,px,f,ev,pe,3000,300)
            temp=p.with_suffix(".pending")
            sweep.write(temp,rows)
            seal.write_text(json.dumps(dict(sha256=sweep.sha(temp),n=width,alpha=a,seed=s,
                core_sha256=sweep.sha(sweep.Path(core.__file__)),epochs=3000,
                lbfgs_max_iter=300,worker="disjoint_tail")),encoding="utf-8")
            temp.rename(p)
            print(f"Tail complete: n={width} alpha={a:g} seed={s}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--width",type=int,default=160)
    p.add_argument("--guard",type=int,default=120)
    p.add_argument("--guard-seed",type=int,default=0)
    args=p.parse_args()
    assert (args.width,args.guard,args.guard_seed) in ((160,120,0),(120,80,0),(120,80,10))
    main(args.width,args.guard,args.guard_seed)
