# Demo1 Gibbs（GS）50 次重复实验计划

## 1. 目标

新增脚本 `experiment/run_demo1_gs.py`，使用 `random_seeds.txt` 中的 50 个随机种子重复运行 `examples/demo1.ipynb` 的模拟实验。每次仅使用 Gibbs 采样拟合模型，最终汇报以下四项指标在 50 次实验中的平均值和样本标准差：

1. FDR（false discovery rate）
2. FNDR（false non-discovery rate）
3. 激活的因子数
4. 协方差估计的 Frobenius norm 误差

不修改 `examples/demo1.ipynb` 或 `bfm` 源码。主实验不运行 CAVI，也不进行 RSP 对齐。

## 2. 数据生成与随机种子

- 按文件顺序读取 `random_seeds.txt` 中的 50 个种子，验证种子数量恰好为 50、互不重复，且均为 `[0, 2**32)` 内的整数。
- 固定 demo1 的模拟设定：$n=100$、$p=1956$、真实因子数 $r=5$。
- 按 demo1 构造块状真实载荷矩阵 $B_0$：第 $k$ 列在从第 $364(k-1)$ 行开始的 500 个连续位置上取 1，其余位置取 0，其中 $k=1,\ldots,5$，行下标从 0 开始。
- 固定真实协方差矩阵 $\Sigma_0=B_0B_0^\top+I_p$，因此所有真实特异方差均为 1。
- 每次使用 `np.random.RandomState(seed)` 生成一份新的数据矩阵：
  ```python
  rng = np.random.RandomState(seed)
  X = rng.multivariate_normal(np.zeros(p), Sigma_true, n)
  ```

  不使用 `np.random.default_rng`，以保持与 notebook 的 NumPy 随机数机制一致。
- 每次实验将同一个 `seed` 同时用于数据生成和 Gibbs 采样（`GibbsBFM(seed=seed)`），使每次拟合独立且可复现。
- 谱 varimax 初始化的种子固定为 `init_seed=2026`，不随实验编号变化。它只影响数值秩不足时的额外载荷列，不与数据或采样随机流混用。
- 记录实际使用的 `gs.seed_`，并核对它与当前实验种子一致。

## 3. Gibbs 设置

每次运行采用以下配置：

```python
gs = GibbsBFM(
    K=50,
    a=4,
    c1=2.5,
    c2=1.0,
    a_sigma=1.0,
    b_sigma=1.0,
    center=False,
    init_method="spectral_varimax",
    init_seed=2026,
    n_iter=  6000,
    burn_in= 3000,
    thin=10,
    seed=seed,
    graph=False,
    chi2_max_normals=1,
    verbose=False,
).fit(X)
```

- 每份数据只运行一条 Gibbs 链，不合并多条链。
- 每次共进行 6,000 次扫描，舍弃前 3,000 次 burn-in；此后 `thin=10`，保留每个 thinning block 的最后一次扫描，共保留 300 个样本。
- 预期输出形状为 `B_samples_.shape == (300, 1956, 50)`、`sigma2_samples_.shape == (300, 1956)`，两个数组均为 float32。
- `chi2_max_normals=1` 用于强制 exact Gamma 路径，避免不同后端自动选择 chi-square 近似而改变实验定义；每次仍记录 `gamma_mode_` 并验证其为 `"exact"`。
- 50 次实验顺序运行。每次完成后保存结果并释放不再需要的模型和后验样本；默认不保存 50 份完整后验样本数组。
- 保存每次的实际采样种子、保留样本数、运行时间、Gamma 路径和 ESS 诊断。Gibbs 没有 CAVI 的 `converged_`/`stop_reason_` 标志，成功完成采样不得解释为链已经收敛。

## 4. 指标定义

### 4.1 FDR 和 FNDR

使用 `gs.Sigma_mean_`（即 `Sigma_mc_`）估计协方差稀疏结构，阈值设为 `1e-4`，与 `script1_CAVI.md` 的当前实验口径一致：

- 非对角元素满足 $|\widehat\Sigma_{ij}|<10^{-4}$ 时估计为零；等于阈值时仍视为非零。
- 真实零元素由 `Sigma_true == 0.0` 确定。
- 仅统计排除对角线的上三角元素，避免对称元素重复计数。
- 将非零元素视为发现，得到 TP、FP、FN 和 TN。

计算：

$$
\mathrm{FDR}=\frac{FP}{TP+FP},
\qquad
\mathrm{FNDR}=\frac{FN}{FN+TN}.
$$

优先调用现有的 `gs.covariance_sparsity_metrics()`，避免指标口径与包内实现不一致。逐次结果同时保存 TP、FP、FN 和 TN，以便后续核算其他指标。

`Sigma_mean_` 是由保留样本计算的 Monte Carlo 后验均值，不是 `B_hat_ B_hat_^\top + diag(sigma2_hat_)` 的 plug-in 协方差；主实验不得改用 `Sigma_`。

### 4.2 激活的因子数

采用 Gibbs 保留样本的 95% 边际经验 HPD 可信区间规则：

```python
n_active = gs.n_factors(
    level=0.95,
    interval="hpd",
    use_aligned=False,
)
```

至少一个载荷元素的边际 HPD 区间排除零时，该因子列被计为激活。主结果使用原始 `B_samples_`，不使用 RSP 对齐后的载荷，也不以载荷点估计的列范数阈值替代可信区间规则。

### 4.3 Frobenius norm 误差

使用 Gibbs 后验均值协方差的绝对 Frobenius 误差：

$$
\left\|\texttt{gs.Sigma\_mean\_}-\Sigma_0\right\|_F.
$$

该指标使用绝对误差，不除以 $\Sigma_0_F$，并与 CAVI 重复实验采用相同的协方差估计口径。

### 4.4 采样诊断

每次至少记录：

- `n_kept`：实际保留的样本数；
- `runtime_sec_`：采样扫描循环时间；
- `wall_sec`：包含预处理和编译等工作的单次实验总 wall time；
- `gamma_mode_` 和 `chi2_normals_`；
- `B_samples_` 与 `sigma2_samples_` 的 bulk ESS 最小值、中位数和均值。

ESS 用于提示 Monte Carlo 误差和混合问题，不作为已经收敛的证明。若实现环境未安装 ArviZ，应在实验开始前明确报错，而不是省略诊断后仍将结果标记为完整实验。

## 5. 汇总方式

- 对四项主要指标的 50 个逐次结果分别计算算术平均值。
- 标准差采用样本标准差，即 `np.std(..., ddof=1)`；不使用均值标准误。
- 激活因子数直接对 50 个整数计数求均值和样本标准差。
- 只有 50 次实验全部成功、种子和配置均通过核对、四项主要指标均为有限值时，才生成并标记完整实验汇总。
- 若存在失败、缺失、非有限指标或配置不一致，明确报告受影响的种子，不将不足 50 次的结果标记为完整实验。
- ESS 诊断单独汇总和报告，不纳入上述四项主要指标的均值与样本标准差。

## 6. 输出文件

- `experiment/results/demo1_gs_runs.csv`：每个种子一行，包含数据/采样种子、FDR、FNDR、激活因子数、Frobenius norm 误差、TP、FP、FN、TN、保留样本数、运行诊断和 ESS 摘要。
- `experiment/results/demo1_gs_summary.csv`：四项主要指标的 `mean` 和 `std`。
- 终端打印逐次进度和最终汇总表。每次完成后以原子写入方式保存进度，支持中断后继续。
- 断点续跑只跳过具有完整且配置一致记录的种子；不得将不同模型参数、阈值或采样设置的结果混入同一次汇总。

## 7. 验证

1. 先用第一个种子按完整参数运行一次，检查数据形状、后验样本形状和 dtype、exact Gamma 路径、指标计算及输出文件格式。
2. 核对第一个种子的 `B_samples_` 为 `(300, 1956, 50)`、`sigma2_samples_` 为 `(300, 1956)`，且所有保留样本有限、噪声方差严格为正。
3. 独立检查一次稀疏指标：上三角排除对角线，真实零和估计零的计数满足 `TP + FP + FN + TN = p * (p - 1) / 2`。
4. 正式运行后核对结果包含恰好 50 个唯一且顺序正确的种子，所有用于汇总的主要指标均为有限值。
5. 从逐次 CSV 独立重算四项主要指标的均值和样本标准差，并与汇总文件核对。
6. 检查随机种子、Gibbs 参数、初始化参数、后端、Gamma 路径和指标阈值均被完整记录，确保实验可复现。
