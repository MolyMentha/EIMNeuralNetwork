"""Generate the experimental report, tables and vector figures from checked outputs."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
P=Path(__file__).resolve().parent;D=P/'data'
order=['standard','post','stage','qdeim','srrqr']
label=dict(zip(order,['Standard EIM','Post-S-EIM','Stage-S-EIM','Q-DEIM','Strong RRQR']))
colors=dict(zip(order,['#222222','#2673AF','#BD541E','#298066','#298066']))
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def bounds(lo,hi,k):
    q=10**k
    return f'[{np.floor(lo*q)/q:.{k}f}, {np.ceil(hi*q)/q:.{k}f}]'
def main():
    src=read(D/'design_audit.json');fem=read(D/'physics_audit.json')
    assert src['operators_sha256']==sha(D/'operators.json') and src['design']==sha(D/'design.npz')
    assert fem['source_sha256']==sha(P/'run_traction.py')
    direct=read(P/'fem/full_response_checks.json');assert direct['status']=='passed'
    assert all(sha(D/k)==v for k,v in direct['inputs_sha256'].items())
    dd=max(abs(a) for v in direct['validation'] for a in v['delta'].values())
    cc=read(P/'certificate/data_final/verification.json'); assert cc['status']=='passed'
    assert read(P/'selectors/load_certificate_validation.json')['status']=='passed'
    s=pd.read_csv(D/'by_operator.csv')
    lc=pd.read_csv(P/'selectors/load_certificate.csv')
    km=pd.read_csv(P/'certificate/data_final/continuous_bounds.csv')
    assert len(km)==50 and not km.duplicated(['grid','seed','method']).any()
    s=s.merge(lc[['seed','n','method','lambda_lower','lambda_upper','max_cardinal_lower','max_cardinal_upper']],on=['seed','n','method'],validate='many_to_one')
    assert len(s)==350 and not s.duplicated(['seed','n','method','mesh']).any()
    assert read(P/'selectors/load_certificate_audit.json')['operators_sha256']==sha(D/'operators.json')
    assert ((lc.lambda_upper/lc.lambda_lower-1)<.000101).all() and ((km.upper/km.lower-1)<.001001).all()
    assert len(s.query('mesh=="refined"'))==175
    b=s.groupby(['mesh','method','n']); cols=['clean_rmse','clean_nrmse_increment','clean_abs_max','gain','random_gain_p95','worst_at_eta01_median','exchanges','lambda_lower','lambda_upper']
    agg=b[cols].median(); agg.to_csv(D/'summary_medians.csv')
    noise=pd.read_csv(D/'noise.csv'); assert len(noise)==1400
    noise.groupby(['mesh','method','n','eta']).median(numeric_only=True).drop(columns=['seed']).to_csv(D/'noise_medians.csv')
    rr=agg.loc['refined']; native=agg.loc['native']; ngrid=sorted(s.n.unique())
    sk=s[s.mesh=='refined']; wide=sk.pivot(index=['seed','n'],columns='method',values=['clean_rmse','gain'])
    pair=[]
    for n in ngrid:
        w=wide.xs(n,level='n')
        for m in order:
            for metric in ['clean_rmse','gain']:
                ratio=w[metric,m]/w[metric,'standard']
                pair.append(dict(n=n,method=m,metric=metric,median_paired_ratio=ratio.median(),lower=int((ratio<1-1e-9).sum()),higher=int((ratio>1+1e-9).sum()),tied=int((abs(ratio-1)<=1e-9).sum())))
    pd.DataFrame(pair).to_csv(D/'paired_vs_standard.csv',index=False)
    ops=read(D/'operators.json')
    sets={(v['seed'],v['n'],v['method']):v for v in ops}
    assert all(set(v['rows'])==set(sets[(k[0],k[1],'qdeim')]['rows']) and not v['exchanges'] for k,v in sets.items() if k[2]=='srrqr')
    F=P/'figures';F.mkdir(exist_ok=True)
    def put(fig,name):
        for ext in ('eps','png'):fig.savefig(F/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(11.5,3.65),layout='constrained')
    markers=['o','s','^','D']
    for m,mk in zip(order[:4],markers):
        v=rr.xs(m,level='method').loc[ngrid]
        for a,key in zip(ax,['clean_rmse','gain','lambda_upper']):
            a.plot(ngrid,v[key],color=colors[m],marker=mk,mfc='white',ms=4,lw=1.4,label=label[m] if m!='qdeim' else 'Q-DEIM / strong RRQR')
    for a,title in zip(ax,['(a) Clean stress RMSE','(b) Stress noise gain','(c) Load Lebesgue constant']):
        a.set_xlabel('Scalar measurements n');a.set_title(title,fontsize=10.5);a.grid(axis='y',lw=.5,color='#ddd');a.spines[['top','right']].set_visible(False)
    ax[0].set_yscale('log'); ax[0].set_ylabel('Stress units')
    ax[1].set_ylabel('Stress / unit traction noise');ax[2].set_ylabel('Certified upper endpoint')
    ax[0].legend(fontsize=7,frameon=False)
    put(fig,'stress_and_stability')
    ks=km.groupby(['grid','method'])[['lower','upper']].median();ks.to_csv(D/'km_certificate_medians.csv')
    fig,aa=plt.subplots(1,2,figsize=(8.5,3.35),layout='constrained')
    for a,k,title in zip(aa,['interior','enriched'],['Interior candidates','Interior + boundary candidates']):
        for j,m in enumerate(order):
            zz=km[(km.grid==k)&(km.method==label[m])]
            assert len(zz)==5
            xs=j+np.linspace(-.12,.12,5)
            a.vlines(xs,zz.lower,zz.upper,lw=1.5,colors=colors[m])
            a.scatter(xs,zz.lower,s=18,marker='o',facecolors='none',edgecolors=colors[m],linewidths=.9)
            a.hlines(zz.lower.median(),j-.18,j+.18,color=colors[m],lw=2)
        a.set_yscale('log');a.set_title(title,fontsize=11);a.set_xticks(range(5),['Std','Post','Stage','Q-DEIM','sRRQR'],fontsize=8);a.grid(axis='y',color='#ddd',lw=.5);a.spines[['top','right']].set_visible(False)
    aa[0].set_ylabel('Continuous scalar pole-space $\\Lambda_{100}$')
    put(fig,'km_boundary_certificate')
    lines=['# 带孔板参数化边界载荷：孔边平均环向应力与连续边界证书','',
    '本实验仅新增实验文件，未修改论文。分开回答三个问题：新载荷的标量测量如何影响应力？载荷插值是否在整条上边界稳定？原带孔板标量极点插值器是否在网格之间出现遗漏的峰值？后两项不是连续应力解的误差证书。','',
    '## 1. 模型与公平性','',
    '沿用 [-1,1]² 去掉半径 0.2 的圆孔、平面应变、E=1、ν=0.3 和左右两边位移 (±1,0)。在原上边 y=1 施加 t=(0,g)，g(x)=(1−x²)² w²/[(x−c)²+w²]。底边及孔边自由；c∈[−0.8,0.8]、w∈[0.075,0.35]，位置和宽度均变化。输出 J 是上孔边 θ∈[π/3,2π/3] 上带符号的 σθθ 按弧长平均，不是最大应力或 von Mises 应力。','',
    '每个种子用 256 个 Latin-hypercube 载荷训练；513 个 Chebyshev–Lobatto 候选坐标，训练载荷不按列归一化。5 个种子、7 个秩、5 种方法共 175 个配置。留出 21×11=231 个参数组合，所有方法相同。每次在线只读取 n 个标量值，FE 积分点不计为传感器。四个固定空间方法共用 Standard EIM 选择的快照列；Stage 每一步换点后用新残差选下一列，故其空间可以改变。τ=f_RRQR=1.05。**本实验训练的是边界载荷空间，不是将已有 KM 极点直接当成力学应力观测。**','',
    'Q-DEIM 在正交基的转置上做列主元 QR；强 RRQR 独立执行强秩揭示交换检验。本批 35 个训练种子–秩组合中，Q-DEIM 初选全部满足强 RRQR 判据，不需要交换，故两者每次选点相同。测试包含必须发生交换的独立矩阵样例。相同结果不是两个不同选点策略的两份独立优势证据。','',
    '## 2. 力学参照、噪声与核查','',
    '原 P3 网格 99,396 位移自由度；第二级局部加密 P3 网格 231,954 自由度。真圆弧上评价应力；网格孔缘以直边逼近，新孔边中点投影到圆上。以同网格直接装配完整解析载荷的 P3 输出为干净对照。对每个算子，若 h_i 是载荷基数函数、S_h 是零增量 Dirichlet 下的离散力学响应，则 a_i=J(S_h h_i)，预测为 J0+Σ a_i g(x_i)。逐分量扰动 |e_i|≤η 时，离散应力的确切最坏增益为 G=Σ|a_i|，最坏总绝对误差为 |干净误差|+ηG。随机对照每个训练种子使用 128 个公共均匀噪声场（按候选坐标配对）；η 为牵引单位中的绝对数，不是每个测量值的相对百分比。','',
    f"无载荷基准应力从 2.948950 变为 2.954441；231 个全载荷的两网格总应力 RMS 差为 {fem['rms_intermesh_full_load']:.6g}，扣除基准后增量的网格间 RMS 差为 {fem['rms_intermesh_load_increment']:.6g}（约为细网格载荷增量 RMS 的 0.96%）。因此下表小误差仅说明同网格的载荷重构准确，不代表同等精度的连续弹性解。在规定算例上额外进行 {direct['extra_direct_solves']} 次细网格直接力学求解，无噪读出与实际最坏正负载荷核查的最大绝对差为 {dd:.3g}。",'',
    '## 3. 完整秩扫描（加密网格）','',
    '每个格子是 **无噪应力 RMSE / 最坏应力增益 G**。先对每个算子的 231 个未见载荷取 RMSE，再对 5 个训练种子取中位数。G 取 5 种子中位数；单位应力与单位牵引采用相同的模型单位。','',
    '| n | '+' | '.join(label.values())+' |','|---:|---:|---:|---:|---:|---:|']
    for n in ngrid:
        lines.append('| '+str(n)+' | '+' | '.join(f"{rr.loc[(m,n),'clean_rmse']:.4g} / {rr.loc[(m,n),'gain']:.5f}" for m in order)+' |')
    lines+=['','### n=40：随机噪声与误差归一化','',
    '| 方法 | 无噪 RMSE / 完整增量 RMS | 随机噪声增益 95% | η=0.01 最坏纯噪声误差 | η=0.01 最坏总误差的算例中位数 |','|---|---:|---:|---:|---:|']
    for m in order:
        r=rr.loc[m,40]; lines.append(f"| {label[m]} | {r.clean_nrmse_increment:.4%} | {r.random_gain_p95:.5f} | {.01*r.gain:.6f} | {r.worst_at_eta01_median:.6f} |")
    lines+=['','在 n=40，普通 EIM 的无噪应力 RMSE 最大；Post 与 Stage 都降低它，Q-DEIM/强 RRQR 的中位数最小。但最坏应力增益的差距远小于无噪误差差距；随机噪声 95% 增益的排序也不等同于最坏增益排序。不能据此声称稳定化对所有载荷、种子或测量预算都更优。G 对应一个有符号的平均输出，而载荷 Lebesgue 常数控制的是整条边上所有位置的最大放大，两者不是同一目标。','',
    '## 4. 连续边界证书','',
    '### 新载荷：整个上边 x∈[−1,1]','',
    '用节点逆矩阵残差与二阶导数控制子区间内部，递归细分覆盖完整区间，分别给出 Λ 和 max_{x,i}|h_i(x)| 的双边界；对存档的二进制输入和文档所述浮点误差模型成立，不是密点扫值。下表的区间是五种子总体中位数的上下界（非置信区间）；最大相对宽度小于 0.01%。','',
    '| 方法 | n=40 全边 Λ 中位数证书 | 35 组中全部基数函数模长均不超过 1.05 的组数 |','|---|---:|---:|']
    for m in order:
        r=rr.loc[m,40];c=lc[lc.method==m]
        assert ((c.max_cardinal_upper<=1.05)|(c.max_cardinal_lower>1.05)).all()
        lines.append(f'| {label[m]} | {bounds(r.lambda_lower,r.lambda_upper,6)} | {(c.max_cardinal_upper<=1.05).sum()}/35 |')
    lines+=['','所有 Post/Stage 配置都通过了候选网格上的阈值，但不是所有配置都通过连续阈值。这不是理论的反例：离散停止只约束候选点。','',
    '### 原 KM 标量极点空间：整个带孔区域','',
    '沿用原秩 100 的五个种子；Standard/Post/Stage 恢复既有算子，Q-DEIM/强 RRQR 是在对应 Ordinary 空间上新做的控制。极点均在材料域外。基数函数任意单位相位线性组合在域内全纯，因此区域 Lebesgue 常数的上确界可在外部正方形四边与整条孔边求得。以 Cauchy 基数乘积公式、保守舍入界和边界分支细分给出双边夹逼；覆盖 50 组且每组相对宽度小于 0.1%。不含附加的 78 个多项式/Laurent 固定模式，不是位移、应力或边界 LSQ 系统的连续证书。','',
    '| 方法 | 原仅内部候选：Λ₁₀₀ 中位数证书 | 原边界富集：Λ₁₀₀ 中位数证书 |','|---|---:|---:|']
    for m in order:
        def interval(k):
            v=ks.loc[(k,label[m])];return bounds(v.lower,v.upper,5)
        lines.append(f'| {label[m]} | {interval("interior")} | {interval("enriched")} |')
    lines+=['','历史两类候选点同时改变了数量和位置，Stage 还可改变极点空间；这里认证既有对象，不能将两列差值解释为某次单独换点的收益。','',
    '## 数据与复算','',
    '[秩扫描与两网格结果](data/summary_medians.csv) · [175 组算子及两网格明细](data/by_operator.csv) · [80,850 条逐载荷应力对照](data/case_errors.csv) · [四档噪声结果](data/noise.csv) · [全部应力传感器权重](data/stress_weights.csv) · [同种子配对胜负](data/paired_vs_standard.csv)。','',
    '[力学误差与稳定性曲线 EPS](figures/stress_and_stability.eps) · [原 KM 证书图 EPS](figures/km_boundary_certificate.eps) · [载荷边界证书](selectors/load_certificate.csv) · [原 KM 连续证书](certificate/data_final/continuous_bounds.csv) · [独立直接求解](fem/full_response_checks.json)。见 [复现说明](README.md)。']
    (P/'RESULTS_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files=[D/'operators.json',D/'case_errors.csv',D/'by_operator.csv',D/'noise.csv',D/'references.csv',D/'summary_medians.csv',P/'selectors/load_certificate.csv',P/'certificate/data_final/continuous_bounds.csv',P/'fem/full_response_checks.json',P/'RESULTS_ZH.md']
    out={'status':'complete_verified','operators':175,'realizations_per_seed':128,'test_profiles':231,'levels':2,'ranks':list(map(int,ngrid)),'case_rows':80850,'noise_rows':1400,'traction_certificates':len(lc),'scalar_KM_certificates':len(km),'extra_direct_fem_solves':direct['extra_direct_solves'],'outputs_sha256':{str(f.relative_to(P)):sha(f) for f in files}}
    (P/'completion.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
if __name__=='__main__': main()
