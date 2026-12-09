# Stabilized EIM 项目

本仓库整理了点交换稳定化经验插值的算法、实验记录与论文源码。

- **Post-S-EIM**：固定已选空间，只修正插值点。
- **Stage-S-EIM**：每次贪心增加原子后进行点交换。
- **随机化 Stage-S-EIM**：每轮重新采样参数候选。

核心实现：`scripts/stabilized_eim_exchange.py`，MATLAB 版本为
`scripts/stabilize_eim_points.m`。有限网格上的停止条件给出
`Lambda_n <= tau*n`，不能自动视为连续域上的证书。

快速检查：

```bash
python -m pip install -r requirements-core.txt
python -m pytest
python scripts/run_stabilized_eim_core_experiments.py --quick --output-dir results/github_smoke
```

论文在 `paper/main.tex`，所引用的 EPS 与参考文献已经一起整理。
可运行 `python tools/build_paper.py` 编译，需要已有本地 TeX 环境。

原始 CSV、种子、配置与审计文件保留在 `results/`。
十维 Poisson 的图使用 n=20:20:240，有理混合解与正弦乘积解的结果均保留。
限幅修正版的负面结果也保留，未人为修改误差或删选种子。

部分历史 PDE 驱动依赖外部 AFEM 参考数据和 MATLAB/Python 项目；
详见 [复现说明](docs/REPRODUCIBILITY.md)，不要把这些驱动误认为已经全部独立化。
旧版 `EIM_PDE.zip` 原样保留；本次新增的是可浏览的目录与说明。
