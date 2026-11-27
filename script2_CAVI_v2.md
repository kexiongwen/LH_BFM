# Demo2 RSR 50 次重复实验计划（v2）

相对 `script2_CAVI_v1.md`，本版只把模拟规模改为 $n=500$、$p=1000$。

## 1. 目标

新增脚本 `experiment/run_demo2_rsr_v2.py`，使用 `random_seeds.txt` 中的 50 个随机种子重复运行 `examples/demo2.ipynb` 的稀疏随机载荷、异方差噪声模拟实验。每次仅使用 `RsrBFM` 拟合模型，最终汇报以下四项指标在 50 次实验中的平均值和样本标准差：

1. FDR（false discovery rate）
2. FNDR（false non-discovery rate）
3. 激活的因子数
4. 协方差估计的 Frobenius norm 误差

不修改 `examples/demo2.ipynb` 或 `bfm` 源码。主实验不运行 Gibbs，也不进行 RSP 对齐。

本计划以当前 `script1_CAVI.md` 的拟合参数和指标口径为基准，估计器改为 `RsrBFM`，数据生成使用 Demo2 设计。Gibbs 与 `RsrBFM` 的 Demo2 实验必须使用同一种子生成相同的数据和真值，以便逐种子比较。

## 2. 数据生成与随机种子

- 按文件顺序读取 `random_seeds.txt` 中的 50 个种子，验证种子数量恰好为 50、互不重复，且均为 `[0, 2**32)` 内的整数。
- 固定 Demo2 的模拟设定：$n=500$、$p=1000$、真实因子数 $r=5$。
- 与 Demo1 不同，Demo2 的真实载荷矩阵、真实噪声方差和真实协方差矩阵也随种子变化。每次实验都必须使用当次生成的 $B_0$、$\sigma^2_{\mathrm{true}}$ 和 $\Sigma_0$ 计算指标，不得复用其他种子的真值。
- 真实载荷矩阵的每个元素独立按“Bernoulli$(1/3)$ 乘以 $U(0,1)$”生成，因此约 $2/3$ 的元素为精确零，但实际零比例随种子变化，不强制固定为某一数值。
- 真实特异方差独立服从 $U(0.1,1.0)$，形成异方差噪声；真实协方差为

  $$
  \Sigma_0=B_0B_0^\top+\operatorname{diag}(\sigma^2_{\mathrm{true}}).
  $$

- 每次使用一个 `np.random.RandomState(seed)`，严格按以下调用顺序生成载荷、噪声和数据：

  ```python
  from scipy.stats import uniform

  rng = np.random.RandomState(seed)
  B_true = (
      rng.binomial(1, 1 / 3, size=(p, r))
      * rng.rand(p, r)
  )
  sigma2_true = uniform.rvs(
      loc=0.1, scale=0.9, size=p, random_state=rng
  )
  Sigma_true = B_true @ B_true.T + np.diag(sigma2_true)
  X = rng.multivariate_normal(np.zeros(p), Sigma_true, n)
  ```

- 不得改变上述随机调用顺序，不得改用 `np.random.default_rng`。向 `uniform.rvs` 显式传入同一个局部 `RandomState`，以保持与 notebook 的全局 `RandomState` 随机流等价，同时避免修改 NumPy 全局随机状态。
- 在谱初始化和固定 `init_seed` 下，`RsrBFM` 的初始化和更新都是确定性的，因此实验种子仅用于生成数据、载荷和真值，不传入 `RsrBFM`。
- `RsrBFM` 的类默认初始化是 `standard_normal`。本计划显式固定 `init_method="spectral"`、`init_seed=2026` 和 float32 推断，不使用该类默认初始化，也不要为每次实验更换初始化种子。

## 3. RSR 设置

每次运行采用以下配置。除估计器改为 `RsrBFM` 并显式指定谱初始化外，先验、预处理、迭代上限和 ELBO 容差与当前 `script1_CAVI.md` 保持一致：

```python
vi = RsrBFM(
    K=50,
    a=10.0,
    c1=2.3,
    c2=1.0,
    a_sigma=1.0,
    b_sigma=1.0,
    center=False,
    max_iter=1000,
    tol=1e-1,
    init_method="spectral",
    init_seed=2026,
).fit(X)
```

- 为与 script1 系列保持相同的预处理和优化定义，本计划固定 `center=False`、`max_iter=1000`、`tol=1e-1`；这些设置优先于 Demo2 notebook 页面中当前的对应配置。
- 旋转和尺度搜索使用 `RsrBFM` 在 float32 下的默认预算：`rotation_tol=1e-3`、`scale_tol=1e-4`、`rotation_max_sweeps=5`、`polish_steps=3`、`scale_max_iter=50`。不要改用 `standard_normal` 初始化。
- 50 次实验顺序运行，不运行 Gibbs，也不调用 `align_factors()`。拟合中的 rotation–scale–rotation 是 `RsrBFM` 的参数扩展，不是事后的 RSP 对齐。
- 保存每次的收敛状态、停止原因、迭代次数、ELBO 末值、`rsr_diagnostics_["accepted"]` 的接受次数、初始化时间、编译时间、循环时间和总 wall time，以便诊断异常。
- 达到 `max_iter=1000` 但未满足 ELBO 容差的运行可以保留用于诊断，但不得将其标记为 `converged_=True`；完整性报告必须单独列出这类种子。

## 4. 指标定义

### 4.1 FDR 和 FNDR

使用 `vi.Sigma_mean_` 估计当次协方差稀疏结构，阈值设为 `1e-4`：

- 非对角元素满足 $|\widehat\Sigma_{ij}|<10^{-4}$ 时估计为零；等于阈值时仍视为非零。
- 真实零元素由当次 `Sigma_true == 0.0` 确定。
- 仅统计排除对角线的上三角元素，避免对称元素重复计数。
- 将非零元素视为发现，得到 TP、FP、FN 和 TN。

计算：

$$
\mathrm{FDR}=\frac{FP}{TP+FP},
\qquad
\mathrm{FNDR}=\frac{FN}{FN+TN}.
$$

优先调用现有的 `vi.covariance_sparsity_metrics()`，避免指标口径与包内实现不一致。逐次结果同时保存 TP、FP、FN 和 TN，以便后续核算其他指标。

`Sigma_mean_` 是 mean-field 变分后验下的协方差均值，不是 plug-in `Sigma_`；主实验不得混用两者。

### 4.2 激活的因子数

采用 `RsrBFM` 继承自 `CaviBFM` 的 95% 边际高斯可信区间规则：

```python
n_active = vi.n_factors(
    method="credible",
    level=0.95,
    use_aligned=False,
)
```

至少一个载荷元素的可信区间排除零时，该因子列被计为激活。主结果使用原始 `mu_` 和 `V_`，不使用 RSP 对齐后的载荷，也不使用 `method="linf"` 替代。每次结果与当次真实因子数 $r=5$ 比较，但汇总量仍是激活因子数本身，不额外改报误差。

### 4.3 Frobenius norm 误差

使用变分后验均值协方差与当次真实协方差之间的绝对 Frobenius 误差：

$$
\left\|\texttt{vi.Sigma\_mean\_}-\Sigma_0\right\|_F.
$$

该指标使用绝对误差，不除以 $\|\Sigma_0\|_F$，并与 Demo2 Gibbs 重复实验采用相同的真值和误差口径。

## 5. 汇总方式

- 对四项主要指标的 50 个逐次结果分别计算算术平均值。
- 标准差采用样本标准差，即 `np.std(..., ddof=1)`；不使用均值标准误。
- 激活因子数直接对 50 个整数计数求均值和样本标准差。
- 只有 50 次实验全部成功、种子和配置均通过核对、四项主要指标均为有限值时，才生成并标记完整实验汇总。
- 若存在失败、缺失、非有限指标或配置不一致，明确报告受影响的种子，不将不足 50 次的结果标记为完整实验。
- `converged_` 与完整实验是不同概念：即使某次拟合成功返回有限指标，达到迭代上限但未收敛的情况仍必须在诊断中明确报告，不得静默忽略。

## 6. 输出文件

- `experiment/results/demo2_rsr_v2_runs.csv`：每个种子一行，包含种子、FDR、FNDR、激活因子数、Frobenius norm 误差、TP、FP、FN、TN，以及收敛、ELBO、参数扩展接受次数和运行诊断。
- `experiment/results/demo2_rsr_v2_summary.csv`：四项主要指标的 `mean` 和 `std`。
- 终端打印逐次进度和最终汇总表。每次完成后以原子写入方式保存进度，支持中断后继续。
- 断点续跑只跳过具有完整且配置一致记录的种子；不得将不同模型参数、阈值、初始化设置或真值生成规则的结果混入同一次汇总。

## 7. 验证

1. 先用第一个种子按完整参数运行一次，检查 `X.shape == (500, 1000)`、`B_true.shape == (1000, 5)`、`sigma2_true.shape == (1000,)` 和 `Sigma_true.shape == (1000, 1000)`。
2. 独立重建第一个种子的真值，核对随机调用顺序、载荷精确零比例、噪声范围以及 `Sigma_true` 的对称性和有限性。
3. 检查 `mu_.shape == (1000, 50)`、`V_.shape == (1000, 50, 50)`、`W_.shape == (500, 50)`、`Phi_.shape == (50, 50)`，模型状态均为 float32 且有限，`elbo_` 长度为 `n_iter_ + 1`，且 `initialization_method_` 为 `"spectral"`。
4. 独立检查一次稀疏指标：上三角排除对角线，真实零和估计零的计数满足 `TP + FP + FN + TN = p * (p - 1) / 2`，且指标使用当次 `Sigma_true`。
5. 正式运行后核对结果包含恰好 50 个唯一且顺序正确的种子，所有用于汇总的主要指标均为有限值。
6. 从逐次 CSV 独立重算四项主要指标的均值和样本标准差，并与汇总文件核对。
7. 检查随机种子、`RsrBFM` 参数、`init_method="spectral"` 和指标阈值均被完整记录；使用相同种子验证 Demo2 Gibbs 与 `RsrBFM` 的数据和真值一致，确保实验可复现且可比较。
