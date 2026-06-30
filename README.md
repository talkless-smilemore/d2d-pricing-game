# 基于干扰定价的 D2D 频谱复用分布式功率控制博弈

这是一个面向博弈论课程报告的完整仿真项目。项目生成带 Rayleigh 衰落的
D2D 蜂窝复用网络，实现分布式干扰定价博弈，并与无定价自私博弈、固定功率
和集中式社会福利优化进行比较。交互界面由 Streamlit 与 Plotly 构建。

## 1. 数学模型

第 \(i\) 个 D2D 链路的 SINR 与速率为：

\[
\mathrm{SINR}_i =
\frac{p_i h_{ii}}
{\sigma^2+\sum_{j\ne i}p_jh_{ji}+P_ch_{ci}},\qquad
R_i=B\log_2(1+\mathrm{SINR}_i).
\]

其对基站产生的干扰为 \(g_{iB}p_i\)，效用为：

\[
U_i=R_i-c_pp_i-\lambda\frac{g_{iB}p_i}{I_{\mathrm{th}}}.
\]

社会福利（价格是转移支付，因此不计入）为：

\[
W=\sum_iR_i-c_p\sum_ip_i,
\quad \text{s.t.}\quad \sum_i g_{iB}p_i\le I_{\mathrm{th}}.
\]

## 2. 算法

- **Proposed Pricing Game**：各 D2D 用户执行阻尼最佳响应，基站按
  \(\lambda^{t+1}=[\lambda^t+\eta(I^t/I_{\mathrm{th}}-1)]_+\) 更新归一化价格。
- **No Pricing Selfish Game**：固定 \(\lambda=0\)，展示未内化干扰外部性时的结果。
- **Fixed Power Baseline**：所有用户固定使用 \(P_{\max}/2\)。
- **Centralized Optimum**：采用 SciPy SLSQP 最大化社会福利并满足干扰约束。
  若没有 SciPy，会自动使用可行坐标搜索回退方案。

给定其他用户功率后，单个用户的目标是严格凹函数。本项目使用其闭式最佳响应，
避免每轮调用标量优化器造成的数值噪声，之后再投影到 \([0,P_{\max}]\)。

## 3. 项目结构

```text
d2d-pricing-game/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── channel.py
│   ├── model.py
│   ├── algorithms.py
│   ├── experiments.py
│   └── plotting.py
├── results/
│   ├── figures/
│   └── csv/
└── tests/
    └── test_basic.py
```

## 4. 安装与运行

建议使用 Python 3.10 或更高版本。

```bash
cd d2d-pricing-game
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Linux/macOS：

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

浏览器会显示五个页面：系统概览、收敛过程、方案比较、敏感性分析和报告说明。
侧边栏可修改用户数、功率、噪声、门限、算法步长、随机种子等参数。

## 5. 测试

```bash
pytest -q
```

测试覆盖网络复现性、SINR/速率有效性、功率边界、固定功率逻辑和集中式约束。

## 6. Python API 与结果导出

```python
from src.config import SimulationConfig
from src.experiments import compare_methods, comparison_dataframe, save_results_to_csv

config = SimulationConfig(N=8, seed=42)
network, results = compare_methods(config)
table = comparison_dataframe(results)
path = save_results_to_csv(table, "comparison.csv")
print(table)
print(path)
```

敏感性分析 API：

```python
import numpy as np
from src.experiments import sweep_num_users, sweep_interference_threshold

users = sweep_num_users(config, range(2, 21, 2))
thresholds = sweep_interference_threshold(
    config, np.logspace(-11, -9, 9)
)
```

CSV 使用 `utf-8-sig` 编码，便于直接用 Excel 打开。Plotly 图可通过
`save_figures()` 保存为交互式 HTML。

## 7. 参数与复现说明

- 功率单位为 W，带宽单位为 MHz，因此速率数值单位为 Mbit/s。
- 信道模型为 \(K d^{-\alpha}|z|^2\)，其中 \(|z|^2\) 服从均值为 1
  的指数分布（Rayleigh 幅度对应的功率增益）。
- 基站位于正方形区域中心，D2D 发射机均匀分布，接收机距离发射机 10–50 m。
- 相同配置与 `seed` 会生成完全相同的拓扑及信道。
- `eta` 是基于相对干扰误差的无量纲步长，推荐从 0.01～0.1 开始调节；真正影响
  用户边际成本的是 \(\lambda g_{iB}/I_{\mathrm{th}}\)。

## 8. 报告建议

先用系统概览说明网络实体与链路，再用收敛图验证价格、功率和干扰的稳定性。
方案对比重点讨论定价机制能否满足干扰约束，以及相对于集中式上界付出的性能
代价。最后用用户数与干扰门限扫描展示规模效应和约束松紧带来的权衡。

> 集中式 SLSQP 求得的是非凸问题的高质量局部解，适合作为数值基准，不应在
> 报告中宣称为经过全局最优性证明的解析解。
