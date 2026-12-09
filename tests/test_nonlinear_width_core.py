"""Independent checks of the unmodified nonlinear CauchyNN evaluation core."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/cauchynn_benchmarks"))
import run_nonlinear_cauchynn_matched as c


def test_boundary_and_real_directions():
    ref=torch.as_tensor(c.make_interior_grid(4),device=c.DEVICE,dtype=torch.float64)
    edge=torch.tensor([[0.,.3],[1.,.3],[.3,0.],[.3,1.]],device=c.DEVICE,dtype=torch.float64)
    for n in (40,80,120,160,200):
        model=c.UnitSquareCauchyNN(n,1234,ref)
        q,_,_,_=model.eval_basis(ref,c.phi_unit_square(ref))
        assert q.shape==(16,n) and model.coeff.numel()==n
        qb,_,_,_=model.eval_basis(edge,c.phi_unit_square(edge))
        assert torch.max(torch.abs(qb)).item()==0.


def test_analytic_operator_matches_autograd():
    x=torch.tensor([[.23,.37],[.61,.71],[.82,.42]],device=c.DEVICE,
                   dtype=torch.float64,requires_grad=True)
    model=c.UnitSquareCauchyNN(40,1234,x.detach())
    with torch.no_grad():model.coeff.copy_(torch.linspace(-.02,.025,40,device=c.DEVICE,dtype=torch.float64))
    q,_,_,_=model.eval_basis(x,c.phi_unit_square(x))
    u=q@model.coeff
    grad=torch.autograd.grad(u.sum(),x,create_graph=True)[0]
    lap=sum(torch.autograd.grad(grad[:,j].sum(),x,retain_graph=True)[0][:,j] for j in range(2))
    for alpha in (1.,10.,50.):
        _,_,_,f=c.exact_nonlinear_diffusion(x,alpha)
        auto=-(1+alpha*u*u)*lap-2*alpha*u*(grad*grad).sum(dim=1)-f
        analytic=model.eval_pde_residual(x,c.phi_unit_square(x),f,alpha)
        torch.testing.assert_close(analytic,auto,atol=1e-11,rtol=1e-11)
