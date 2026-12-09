# Thm. 3.6: exhaustive finite-dictionary path experiment

**Question.** For a randomly constructed interpolation trajectory, how often is the actual selected snapshot at least a factor \(\theta\) of the optimal residual **at that trajectory's present state**? Does reducing the interpolation norm force an improvement in this event?

## Locked design and scope

We freeze one dictionary of 1,024 pole pairs with independent uniform angles and radii in \([1.35,1.85]\), and 128 scrambled Sobol physical evaluation points in \([-1,1]^2\). We use the manuscript's boundary-conforming product-Cauchy dictionary and normalize each atom by the maximum modulus on the physical grid, as in the main rational experiment. A finite atom set and a finite physical grid deliberately make both suprema exhaustive, up to floating-point arithmetic. The finite parameter distribution is **uniform on the frozen atoms**, not the original continuous dual annulus.

For each fixed budget \(N=8,32,128,512,2048,8192\), run 192 fresh independent paired replications to rank 24. In each pair, Standard Randomized EIM and Randomized Stage-S-EIM draw the same indices at each step, independently with replacement from the frozen dictionary. State trajectories are allowed to differ after an exchange. Both use the same pivot search and same norm. Stage applies the existing determinant-increasing exchange with \(\tau=1.05\) at **every** rank; Standard never exchanges. At rank zero with all atom norms one, both take the first atom drawn. Bad weak-selection events are recorded and do not remove or restart a run.

For each realized state compute \(\sigma_k=\max_{j\le1024}R_k(\mu_j)\) by exhaustive scanning. The reference neither selects a new atom nor changes the trajectory. Also count the exact cardinality \(m_{\theta,k}\) of \(R_k\ge\theta\sigma_k\). The conditional miss probability for that state is exactly \((1-m_{\theta,k}/1024)^N\); this is not the probability that a whole evolving path fails. The whole-path event is measured directly over independent replications: every one of the first 8, 16, or 24 selected atoms meets the threshold. Per-cell intervals are Wilson 95% intervals, not simultaneous claims or CIs for the paired contrasts.

## Results

Entries below are numbers of full paths passing all 24 steps out of 192 paired replications for each budget. The actual algorithm histories, not a synthetic combination of frozen states, determine the outcome.

| Budget | \(\theta=0.8\), Standard | Stage | \(\theta=0.9\), Standard | Stage |
|---:|---:|---:|---:|---:|
| 8 | 0 | 0 | 0 | 0 |
| 32 | 0 | 0 | 0 | 0 |
| 128 | 0 | 0 | 0 | 0 |
| 512 | 103 | 104 | 2 | 1 |
| 2048 | 188 | 188 | 136 | 137 |
| 8192 | 192 | 192 | 191 | 191 |

At \(N=2048\), \(\theta=0.9\), Standard and Stage passed 70.8% (95% Wilson: 64.0–76.8%) and 71.4% (64.6–77.3%) of full paths. At the last step **alone**, their rates were 99.0% and 97.4%, showing why a single-step result cannot stand in for the theorem's joint event. Stage reduced the pre-step-24 median Lebesgue constant from 7.58 to 6.02, but the full-path hit rate barely changed (36 Standard-only passes, 37 Stage-only). A bound on the amplification does not rank the measures of the actual near-maximal parameter sets. The tail data are consistent with both methods reaching high probability at \(N=8192\) on **this finite test**, not evidence of general sample efficiency or a validation of the continuum rate.

At least one maximizing atom always has probability \(1/1024\) at each step. A direct finite-support union bound makes \(24(1-1/1024)^N\le0.05\) for \(N\ge6319\), irrespective of the interpolation strategy, so 8192 tests a conservative sufficient regime in the finite analogue. This is not a numerical evaluation of the continuous \(\kappa\rho_k^p\) budget in Theorem 3.6.

## Reproduce and audit

Run `py -B run.py`, `py -B audit.py`, and `py -B plot.py` here. The full experiment covered 2,304 paths and 55,296 reached states. The primary solver uses a rank-one residual update, refreshing the entire residual after exchanges. The audit reconstructs 1,728 states using direct collocation, reproducing all audited selected atoms, nodes, exchanges, and good counts, with maximum relative residual-score discrepancy \(5.86\times10^{-14}\).

- [Protocol](protocol.json) · [Audit and checksums](audit.json)
- [Full-path summary](path_summary.csv) · [Paired match counts](paired_path_counts.csv) · [Per-step summary](step_summary.csv)
- [Raw states (CSV/GZIP)](raw.csv.gz) · [Frozen data and row histories](run_states.npz)
- Figure: [EPS](finite_path_hits.eps), [PDF](finite_path_hits.pdf), [PNG](finite_path_hits.png)
