# Thm 3.5：十维 Poisson 实验复现

从项目根目录运行以下命令。使用新输出目录，不覆盖已有实验。随机选基使用支持 CUDA 的 PyTorch，固定字典及 PDE 拟合使用 NumPy/SciPy。固定基线脚本会核对原实验归档中的字典哈希和前 80 轮选点。

```powershell
$out = "results/poisson10d_linear_stage_rerun"
python -u scripts/run_poisson10d_large_stage_fixed.py --output "$out/fixed"
python -u scripts/run_poisson10d_linear_stage.py --output $out
python scripts/audit_poisson10d_linear_stage.py --output $out --deep-endpoints
python scripts/check_poisson10d_linear_quadrature.py --output $out
python scripts/check_poisson10d_linear_all_seeds.py --output $out
python scripts/report_poisson10d_linear_stage.py --output $out
```

只需续跑因中断而尚未结束的随机实验时，在第二条 Python 命令后加 `--resume`；程序会检查协议及各已完成路径的哈希。正式协议、软件版本和共用源码的哈希见 [protocol.json](protocol.json)。

## 问题与误差

在 $\Omega=(0,1)^{10}$ 上求 $-\Delta u=f,\ u|_{\partial\Omega}=0$。对 $t\in[-1,1]^{10}$，原子为

\[
g_t(x)=\prod_{j=1}^{10}\frac{4x_j(1-x_j)}{x_j-(0.5+0.28t_j+0.30\,\mathrm i)}.
\]

第一个精确解是 64 个独立于选基的参数构造的实部有理混合（参数为单独的扰动 Sobol 设计，实权重的绝对值之和为 1）；第二个是 $\prod_{j=1}^{10}\sin(\pi x_j)$。两个右端均取精确解的解析负 Laplacian。同一条路径为两个右端提供同一个空间。

选择时按 1,024 个共用空间点上的最大模归一化。给定 $n$ 个复原子后，将其实、虚部作为 $2n$ 个实方向，在另外 8,192 个共用空间点最小化强形式残差；列归一化后用 QR 和秩截断最小二乘（相对阈值 $10^{-12}$）。报告的 $H^1$ 是**完整**相对范数：在独立的 32,768 个测试点上，以 $e=u_n-u_\star$ 计算

\[
e_{L^2}^2=\frac{\sum_i |e(x_i)|^2}{\sum_i |u_\star(x_i)|^2},\qquad
e_{H^1}^2=
\frac{\sum_i (|e(x_i)|^2+\|\nabla e(x_i)\|_2^2)}
     {\sum_i (|u_\star(x_i)|^2+\|\nabla u_\star(x_i)\|_2^2)}.
\]

梯度使用解析导数，不使用有限差分或网格插值。测试点不参与选基和拟合。各秩独立重拟合输出系数，但选基路径使用前缀，不把不同秩视为独立重复。

## 预算与解释

每条随机路径每轮新抽 $N_k=\lceil Ak\rceil$ 个十维参数，按最大插值残差选一个复原子，并在该轮检查阈值 $\tau=1.05$ 的换点条件。不同 $A$ 共用相同种子和同一轮候选随机序列的前缀，不同轮次使用单独的子流。标准 EIM 不换点，反复扫描同一固定张量字典，并以秩一更新复用残差。评分累计数用于描述字典搜索，**不是**运行时间或相同浮点运算成本。

随机结果使用全部十个种子，独立性单位是种子而不是 16 个秩或两个右端。定理 3.5 讨论选择范数中对解析字典的空间逼近；本测试的有限秩 PDE 误差不能直接测出该定理的渐近指数或成功概率。
