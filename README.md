# PINN-MPC 污水处理精准调控仿真与可视化源代码

> 《当代水处理技术及研究进展》课程科研汇报配套开源代码仓库  
> **汇报题目**：《从被动处理到主动决策——人工智能驱动的污水处理精准调控技术及研究进展》  
> *From Reactive Treatment to Proactive Decision-Making: AI-Driven Precision Control in Wastewater Treatment*  
> **作者**：袁泽同（522026250134） | **指导教师**：任洪强 教授、王瑾丰 副教授

---

## 一、仓库内容与核心亮点

本仓库完整开源课程汇报中**全部自主编写的 Python 仿真代码、原创学术信息图与科研图表绘制代码、动态仿真视频渲染脚本及可复现数据**：

1. **连续流化学除磷机理代理模型与三策略闭环对照（`simulation/`）**
   - 基于质量守恒方程 $V\frac{dC}{dt}=Q(t)[C_{\mathrm{in}}(t)-C]-V\cdot r(C,u)$ 与双底物饱和化学除磷动力学（Szabó/Takács 机理），采用四阶龙格-库塔（RK4）求解。
   - 统一 48 h 昼夜双峰 + 双高斯进水冲击、30 min 纯滞后（$\tau_d=0.5\ \mathrm{h}$）、传感高斯噪声（$\sigma=0.015\ \mathrm{mg/L}$）及泵限幅（$u\in[0,18]\ \mathrm{mg\ Al/L}, |\Delta u|\le 3.5$），对比：
     - **策略 A**：固定投药控制（按 85 分位负荷定值投加）
     - **策略 B**：传统反馈 PI 控制（含抗积分饱和与速率限幅）
     - **策略 C**：约束经济型 Smith-MPC（预测时域 $N_p=8$、控制时域 $N_c=4$、Smith 滞后观测器 + 5% 真实预报误差 + SciPy `L-BFGS-B` 实时寻优）
   - 包含 **20 组敏感性与失配扫描实验**（HRT、冲击强度、传感噪声、MPC 内部动力学 $k_{\max}$ 失配），如实揭示经济贴边运行在物理饱和、高噪声与乐观失配下的工程边界。
2. **原创学术信息图与 300 DPI 科研图表（`figures/`）**
   - `fig_pinn_mpc_arch.png`：PINN-MPC 五阶段一体化闭环架构图
   - `fig_lag_phase_mechanism.png`：纯滞后相位偏移（$-\omega\tau_d$）与前瞻削峰机制图
   - `fig_chemp_pathway.png`：化学除磷双路径竞争反应（$\mathrm{MePO}_4$ 沉淀 vs. $\mathrm{Al(OH)}_3$ 水解吸附）与碱度—硝化跨工艺耦合图
   - `lab_rtd_curve.png` / `lab_mep_curve.png` / `lab_mpc_receding.png` / `lab_sim_baseline.png` / `lab_sim_sensitivity.png`
3. **真实仿真数据驱动的 52 秒动态演示视频（`video/`）**
   - 基于 `simulation/results/baseline_simulation.csv` 逐帧驱动双反应池动画与 3 组同步动态曲线，通过 FFmpeg 管道直接编码为 1280×720、24 fps、H.264 高兼容 MP4（1248 帧）。
4. **26 篇顶刊核验文献清单（`references/`）**
   - 全部 26 篇参考文献均经 CrossRef / PubMed 逐篇核验，含 DOI 与实验验证层级记录。

---

## 二、目录结构

```text
wwtp-pinn-mpc-control/
├── simulation/
│   ├── model.py                         # 连续流化学除磷机理代理模型（双底物动力学 + RK4 + 双冲击）
│   ├── controllers.py                   # 固定投药 / 反馈 PI / 约束经济型 Smith-MPC 控制器
│   ├── run_experiment.py                # 统一扰动 48 h 闭环对照主引擎
│   ├── analysis.py                      # 20 组 HRT / 冲击 / 噪声 / 动力学失配敏感性扫描
│   └── results/                         # 真实运行生成的全部可复现 CSV / JSON 结果
├── figures/
│   ├── prepare_journal_and_lab_figs.py  # 全部原创学术信息图、机理图与仿真结果图绘制源码
│   └── lab_style/                       # 300 DPI 自主绘制高清成品图
├── video/
│   ├── generate_video.py                # 1248 帧 Matplotlib + FFmpeg 动态仿真视频渲染源码
│   ├── video_poster.png                 # 视频峰值冲击对照关键帧
│   └── control_simulation.mp4           # 52 s 实跑动态仿真对比视频
├── references/
│   ├── bibliography.md                  # 26 篇核验参考文献（与汇报正文 [1]-[26] 一一对应）
│   └── literature_notes.md              # 候选文献核验记录与实验层级辨析
├── requirements.txt
└── README.md
```

---

## 三、核心仿真结果预览

![48h基准仿真对比](figures/lab_style/lab_sim_baseline.png)

| 控制策略 | 48 h 累计药耗 (kg Al) | 摩尔比 Al:ΔP | 出水平均 TP ± 标准差 (mg/L) | 峰值 TP (mg/L) | 累计超标时长 (h) | 累计超标磷负荷 (kg P) |
|---|---:|---:|---:|---:|---:|---:|
| **A: 固定投药** | 438.4 | 3.75 | 0.272 ± 0.153 | 0.749 | 5.83 | 1.040 |
| **B: 反馈 PI** | 341.5 | 3.01 | 0.358 ± 0.122 | 0.664 | 7.42 | 0.715 |
| **C: 经济型 Smith-MPC** | **269.5 (-38.5%)** | **2.44** | **0.444 ± 0.025** | **0.540** | **1.58** | **0.059** |

> **科学声明**：本模型为面向课程教学与控制律机制对比的简化集总参数机理代理模型，未经特定污水厂实测率定，不宣称具备直接的实际工程预测能力。

---

## 四、一键复现步骤

```bash
# 1. 安装依赖 (Python >= 3.10, 需系统已安装 FFmpeg 或配置 PATH)
pip install -r requirements.txt

# 2. 运行 48 h 三策略基准闭环仿真
python simulation/run_experiment.py

# 3. 运行 20 组敏感性与动力学失配扫描
python simulation/analysis.py

# 4. 生成全部 300 DPI 原创机理图、仿真图与信息图
python figures/prepare_journal_and_lab_figs.py

# 5. 生成 52 s 真实数据驱动动态仿真对比视频
python video/generate_video.py
```
