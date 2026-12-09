"""Pointwise EIM and equal-budget row selectors for the traction experiment.

Everything is real-valued. Input orientation is candidates x training functions.
Only the specified candidate grid is searched. No load/FE/test information enters.
"""
import numpy as np
import scipy.linalg as la

METHODS = ("standard", "post", "stage", "qdeim", "srrqr")


def _qr(a):
    return la.qr(a, mode="economic", check_finite=False)


def _qdeim(U):
    # CPQR of the TRANSPOSE of the orthonormalized candidate evaluation matrix.
    return la.qr(U.T, mode="economic", pivoting=True, check_finite=False)[2]


def _weights(U, rows):
    return la.solve(U[rows].T, U.T, check_finite=False).T


def strong_rrqr(F, k, f=1.05):
    """Strong rank-revealing *column* selection, Gu--Eisenstat volume test.

    Unoptimized reference implementation: recompute the projected blocks after
    each swap instead of maintaining their triangular factors incrementally.
    Returns selected columns plus final certificate/history. F may have >k rows.
    """
    F = np.asarray(F, dtype=np.float64)
    m, n = F.shape
    if not 1 <= k <= min(m, n) or not f > 1:
        raise ValueError("Require full-rank leading k and f>1")
    perm = la.qr(F, mode="economic", pivoting=True, check_finite=False)[2].copy()
    hist = []
    for _ in range(2000):
        sel, tail = perm[:k], perm[k:]
        Q1, A = _qr(F[:, sel])
        # R22's column lengths do not require a specific orthogonal completion.
        rem = F[:, tail]
        B = Q1.T @ rem
        C = la.solve_triangular(A, B, check_finite=False)
        rinv = la.solve_triangular(A, np.eye(k), check_finite=False)
        invrow = np.linalg.norm(rinv, axis=1)
        gamma = np.zeros(tail.size) if m == k else np.linalg.norm(rem-Q1@B, axis=0)
        # |det vol(A_after)/vol(A_before)|^2 for a candidate column swap.
        coef = np.hypot(C, invrow[:,None]*gamma[None,:])
        peak = float(coef.max(initial=0.))
        if peak <= f:
            sigma_k = la.svdvals(F,check_finite=False)[k-1]
            sigma_ratio = float(la.svdvals(A,check_finite=False)[-1]/sigma_k)
            return sel.copy(), dict(rrqr_bound=peak,
                rrqr_max_interpolation_coefficient=float(abs(C).max(initial=0.)),
                rrqr_max_trailing_column_norm=float(gamma.max(initial=0.)),
                rrqr_sigma_ratio=sigma_ratio,
                rrqr_sigma_lower_bound=1/np.sqrt(1+f*f*k*(n-k)),
                rrqr_factor_reconstruction=float(np.linalg.norm(F[:,sel]-Q1@A,ord="fro")
                                                /np.linalg.norm(F[:,sel],ord="fro")),
                history=tuple(hist), rrqr_f=f)
        i,j = np.unravel_index(coef.argmax(),coef.shape)
        hist.append((int(perm[i]),int(perm[k+j]),peak))
        perm[i],perm[k+j] = int(perm[k+j]),int(perm[i])
    raise ArithmeticError("Strong RRQR safety limit; result is NOT certified")


def exchange(U, rows, tau=1.05):
    """Square local row-volume safeguard on the complete candidate grid."""
    rows = np.array(rows, dtype=int, copy=True)
    hist = []
    for _ in range(2000):
        H = _weights(U,rows)
        val = abs(H)
        val[rows] = 0.  # cardinal rows are exactly identity in exact arithmetic
        r,i = np.unravel_index(val.argmax(), val.shape)
        peak = float(val[r,i])
        if peak <= tau:
            return rows, tuple(hist)
        hist.append((int(rows[i]),int(r),peak))
        rows[i] = r
    raise ArithmeticError("Maxvol safety limit; result is NOT certified")


def _record(T, U, rows, cols, hist=(), total=None, ext=None):
    rows = np.array(rows,dtype=int,copy=True)
    cols = np.array(cols,dtype=int,copy=True)
    H = _weights(U,rows)
    ident_err = float(np.linalg.norm(H[rows]-np.eye(len(rows)), np.inf))
    if ident_err > 1e-8:
        raise ArithmeticError(f"Cardinal defect: {ident_err}")
    d = dict(rows=rows,cols=cols,exchanges=len(hist) if total is None else total,
             last_exchanges=len(hist),history=tuple(hist),
             cond_nodes=float(np.linalg.cond(T[np.ix_(rows,cols)])),
             orth_basis_cond=float(np.linalg.cond(U[rows])),
             cardinal_max=float(abs(H).max()),lambda_candidate=float(abs(H).sum(axis=1).max()),
             cardinal_defect=ident_err,rrqr_bound=None)
    if ext is not None: d.update(ext)
    return d


def build_selectors(training, ranks, candidate_x=None, tau=1.05, rrqr_f=None):
    """Return dict[(method,n)] with 0-based candidate rows and snapshot cols.

    Input T is the candidate-point (row) by training snapshot (column) matrix;
    every method receives exactly the same T, without column rescaling. Ties use
    first training column, then first maximizing row. n-dimensional orthogonal
    coordinates are recomputed with Householder QR at every enrichment. The
    original snapshot column indices remain the portable off-grid representation.
    """
    T = np.array(training,dtype=np.float64, order="F",copy=True)
    want = sorted(set(int(i) for i in ranks)); rrqr_f = tau if rrqr_f is None else rrqr_f
    if T.ndim!=2 or not np.all(np.isfinite(T)) or not want or want[0]<1 or want[-1]>min(T.shape):
        raise ValueError("Need finite matrix and applicable ranks")
    if tau<=1 or rrqr_f<=1: raise ValueError("This implementation requires thresholds >1")
    if candidate_x is not None:
        x=np.asarray(candidate_x).reshape(-1)
        if x.size!=len(T) or len(np.unique(x))!=len(x) or not np.isfinite(x).all():
            raise ValueError("candidate_x must list the distinct coordinates of T's rows")
    guard=64*np.finfo(float).eps*np.max(abs(T))
    out={}
    for stage in [False,True]:
        R=T.copy(); rows=np.empty(0,int); cols=[]; cumulative=0; history=[]
        for n in range(1,want[-1]+1):
            A=abs(R)
            if cols: A[:,cols]=0.; A[rows]=0.
            c=int(A.max(axis=0).argmax()); r=int(A[:,c].argmax())
            peak=float(A[r,c])
            if peak<=guard: raise ArithmeticError(f"Unresolvable greedy pivot n={n}, stage={stage}, value={peak}")
            cols.append(c); rows=np.r_[rows,r]
            U,_=_qr(T[:,cols])
            hist=()
            if stage:
                rows,hist=exchange(U,rows,tau); cumulative+=len(hist)
                history.append((n,c,r,peak,hist))
            if n in want:
                if stage:
                    out["stage",n]=_record(T,U,rows,cols,hist,cumulative,
                                       dict(stage_history=tuple(history),training_pivot=peak))
                else:
                    out["standard",n]=_record(T,U,rows,cols,ext=dict(training_pivot=peak))
                    post,h=exchange(U,rows,tau)
                    out["post",n]=_record(T,U,post,cols,h)
                    qrows=_qdeim(U)[:n]
                    out["qdeim",n]=_record(T,U,qrows,cols)
                    strong,cert=strong_rrqr(U.T,n,rrqr_f)
                    out["srrqr",n]=_record(T,U,strong,cols,cert["history"],ext=cert)
            if n<want[-1]:
                R=T-U@la.solve(U[rows],T[rows],check_finite=False)
    return out
