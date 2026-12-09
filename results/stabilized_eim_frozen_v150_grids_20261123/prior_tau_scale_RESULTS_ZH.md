# 扩大规模的 tau–Lebesgue 常数实验

本组单独扩大插值算子与 tau 消融，不重复运行旧 PDE 求解实验。旧结果不修改。

三个字典、种子[1 2 3 4 5]、n=[10 20 30 40 50 60 70 80 90 100 110 120 130 140 150]、tau=[1 1.01 1.05 1.1 1.2 2]。候选/固定字典规模1024；1D选取点513；2D选取点65^2；独立点16384 / 128^2。

保存105条完整选基轨迹：Standard及各tau的Stage；Post对每个Standard前缀空间独立交换节点，不是额外选基训练。
21项正确性检查通过；2925条诊断、5850条目标误差、2925条对齐噪声结果及39条同算子密网格检查均已核对。

## n=150：独立点评估的 Lebesgue 常数，均值 ± 样本标准差

| 字典 | tau | Post-S-EIM | Stage-S-EIM |
|---|---:|---:|---:|
| cauchy1d_fixed Standard | — | 6.251 ± 1.14 | 同左 |
| cauchy1d_fixed | 1 | 3.166 ± 0.0853 | 3.022 ± 0.121 |
| cauchy1d_fixed | 1.01 | 3.182 ± 0.103 | 2.99 ± 0.065 |
| cauchy1d_fixed | 1.05 | 3.334 ± 0.192 | 3.188 ± 0.196 |
| cauchy1d_fixed | 1.1 | 3.613 ± 0.348 | 3.957 ± 0.558 |
| cauchy1d_fixed | 1.2 | 4.513 ± 0.215 | 4.77 ± 1.04 |
| cauchy1d_fixed | 2 | 6.251 ± 1.14 | 6.251 ± 1.14 |
| product2d_fixed Standard | — | 133.6 ± 25.9 | 同左 |
| product2d_fixed | 1 | 85.45 ± 16.2 | 78.24 ± 5.49 |
| product2d_fixed | 1.01 | 85.56 ± 10.7 | 86.92 ± 19 |
| product2d_fixed | 1.05 | 101.6 ± 18.6 | 82.53 ± 9.48 |
| product2d_fixed | 1.1 | 111.4 ± 18.2 | 86.45 ± 17.1 |
| product2d_fixed | 1.2 | 120.3 ± 14.3 | 111.1 ± 29.4 |
| product2d_fixed | 2 | 133.6 ± 25.9 | 131.2 ± 24.4 |
| product2d_randomized Standard | — | 122.1 ± 11.4 | 同左 |
| product2d_randomized | 1 | 74.73 ± 4.2 | 77.1 ± 4.95 |
| product2d_randomized | 1.01 | 74.93 ± 4.27 | 71.66 ± 4.93 |
| product2d_randomized | 1.05 | 86.6 ± 16.6 | 76.09 ± 6.15 |
| product2d_randomized | 1.1 | 87.88 ± 4.52 | 98.27 ± 10.2 |
| product2d_randomized | 1.2 | 107.8 ± 13.7 | 94.94 ± 15.2 |
| product2d_randomized | 2 | 122.1 ± 11.4 | 122.6 ± 11.9 |

## 关系分析

tau约束单个cardinal函数的离散最大值：max|h_i|<=tau，因此Lambda_train<=tau*n。不是Lambda<=tau，也不是与n无关的一致界。
Post固定Standard空间、初始节点；Stage改变后续选基轨迹。各方法和各tau使用配对候选流、相同网格与种子。
Post-S-EIM：逐相邻tau增大的1125个配对比较中，经验Lambda上升872次、下降147次、近似不变106次。不能预设实际Lambda随tau单调。
Stage-S-EIM：逐相邻tau增大的1125个配对比较中，经验Lambda上升790次、下降243次、近似不变92次。不能预设实际Lambda随tau单调。

## n=150、tau=1.05：与 Standard 的配对比较

| 字典 | 方法 | 平均值下降比例 | 五种子中Lambda更小的个数 | 平均交换数 |
|---|---|---:|---:|---:|
| cauchy1d_fixed | Post-S-EIM | 46.67% | 5/5 | 42.60 |
| cauchy1d_fixed | Stage-S-EIM | 48.99% | 5/5 | 173.40 |
| product2d_fixed | Post-S-EIM | 23.93% | 4/5 | 68.20 |
| product2d_fixed | Stage-S-EIM | 38.23% | 5/5 | 438.20 |
| product2d_randomized | Post-S-EIM | 29.10% | 5/5 | 67.20 |
| product2d_randomized | Stage-S-EIM | 37.71% | 5/5 | 429.60 |

## 同一算子的更密网格检查（仅第一个种子、最大n）

不重新选基/选点，只将原算子评估在2049个1D点或129^2个2D点；这些点包含旧选取网格。
选取网格上hmax<=tau的算子，在加密网格上有31/36条超过tau*(1+1e-8)。这不否定离散界，说明不能把网格证书自动推广到连续区域。

## 目标插值误差（n=150、tau=1.05）

| 字典 | 目标 | 方法 | 相对经验L2误差 |
|---|---|---|---:|
| cauchy1d_fixed | exp_half_x | Standard | 4.4649e-05 ± 3.44e-05 |
| cauchy1d_fixed | sin_3pi_x | Standard | 1.2396e-04 ± 3.38e-05 |
| cauchy1d_fixed | exp_half_x | Post-S-EIM | 3.6860e-05 ± 2.53e-05 |
| cauchy1d_fixed | sin_3pi_x | Post-S-EIM | 1.0293e-04 ± 2.55e-05 |
| cauchy1d_fixed | exp_half_x | Stage-S-EIM | 3.7663e-05 ± 2.55e-05 |
| cauchy1d_fixed | sin_3pi_x | Stage-S-EIM | 1.1099e-04 ± 3.27e-05 |
| product2d_fixed | manufactured_poisson_u | Standard | 1.2252e-05 ± 3.52e-06 |
| product2d_fixed | sin_pi_x_sin_pi_y | Standard | 1.2867e-03 ± 6.34e-04 |
| product2d_fixed | manufactured_poisson_u | Post-S-EIM | 1.2213e-05 ± 4.01e-06 |
| product2d_fixed | sin_pi_x_sin_pi_y | Post-S-EIM | 7.7800e-04 ± 1.15e-04 |
| product2d_fixed | manufactured_poisson_u | Stage-S-EIM | 1.1256e-05 ± 2.21e-06 |
| product2d_fixed | sin_pi_x_sin_pi_y | Stage-S-EIM | 6.4069e-04 ± 1.50e-04 |
| product2d_randomized | manufactured_poisson_u | Standard | 1.8841e-05 ± 2.80e-06 |
| product2d_randomized | sin_pi_x_sin_pi_y | Standard | 9.1785e-04 ± 3.02e-04 |
| product2d_randomized | manufactured_poisson_u | Post-S-EIM | 1.3729e-05 ± 1.96e-06 |
| product2d_randomized | sin_pi_x_sin_pi_y | Post-S-EIM | 8.0012e-04 ± 2.00e-04 |
| product2d_randomized | manufactured_poisson_u | Stage-S-EIM | 1.0971e-05 ± 4.24e-06 |
| product2d_randomized | sin_pi_x_sin_pi_y | Stage-S-EIM | 6.6909e-04 ± 1.22e-04 |

## 解释与限制

- tau>1时，每次接受交换使固定空间插值行列式至少增大tau倍；交换次数界依赖初始行列式与可达最大行列式，不是只依赖tau。tau=1只作为有限网格对照。
- Post交换数是各个固定前缀空间从Standard节点开始的交换数；Stage是从第1轮到当前n的累计交换数，两者不能当作相同计算预算。
- candidateColumns记录候选列数；扫描、交换、测试点评估是不同工作。不比较CPU/GPU时间，也不宣称tau之间实际计算量相同。
- 逐tau相邻差与五种子标准差用于描述，不是多重检验控制后的显著性结论；不挑最佳种子，不将低Lambda当成任意目标/PDE误差必然更低。
- 独立网格与加密网格只给经验最大值；1D另输出解析Lipschitz上界公式，浮点计算不是区间认证。
- n=10:10:150是同一完整轨迹的前缀，不是独立训练。与旧n<=40结果的字典规模和网格也不同，不能把差异全归因于n。
- 源码快照、逐文件SHA256、全选基状态与独立审计均保留。图像完成视觉检查后才把状态标记complete_verified。

## 扩大规模揭示的离网格放大：交付前追加核查

不能只强调相对于Standard的改善：二维高阶算子在独立点上的Lebesgue常数明显高于训练网格值。
固定二维字典、种子1、n=150的两种独立计算如下（数值按终端输出舍入）：

| 方法 | 训练网格Lambda | 独立点Lambda | 原始字典直接计算Lambda | 两种cardinal矩阵相对Frobenius差 | 独立点最大值位置 |
|---|---:|---:|---:|---:|---|
| Standard | 33.448419 | 150.99279 | 150.99279 | 6.184e-9 | (-0.9921875, 0.5234375) |
| Stage-S-EIM, tau=1.05 | 10.960717 | 80.79761 | 80.79761 | 3.911e-9 | (-0.5078125, 0.9921875) |

交叉计算分别用保存的残差基变换与原始归一化字典直接形成插值算子；两者基本一致。
原始插值矩阵条件数分别约9.344e8和5.786e8，所以不能称原始基矩阵条件良好；
但这次观测到的数倍离网格放大并非由保存的基变换误差制造。
最大值都位于距离边界仅0.0078125的测试点。65点/方向的均匀训练网格没有充分控制这类边界附近峰值。

因此，当前实验支持“有限选取网格上的max|h_i|控制”和这组对照中较低的独立点经验Lambda，
不支持“连续区域内一致稳定”或“Lambda随n一致有界”。下一步应另设固定参数池、固定n的选点网格
加密/边界聚集节点对照；不在看过本组独立点评估后静默替换网格或混入新结果。

额外逐前缀核查：90条Stage轨迹的13500个前缀均满足离散阈值；105条轨迹每条都包含150个不同的原子，
所有pivot均高于预设1e-13阈值。5850条目标误差与2925条噪声记录的完整键唯一性检查通过。
运行环境为MATLAB 26.1.0.3203278 (R2026a)、PCWIN64，批处理使用singleCompThread。

资源列说明：candidateColumns是生成当前空间的上游轨迹累计候选列访问数；固定字典的同一列在不同轮被重复访问会重复计数。
Post复用Standard空间，该列不表示Post另执行了一遍选基扫描。交换数与候选列访问数是不同逻辑工作。

图表仅调整全局字体以避免长标题裁切（AxesFontSize=9、TitleFontSizeMultiplier=0.9、LegendFontSize=9），
不改动数据或训练源码；首次默认样式的PNG/EPS保存在figures_original_default_style子目录。

交付核查：5张PNG均已外部打开检查，对应EPS存在；状态complete_verified。
