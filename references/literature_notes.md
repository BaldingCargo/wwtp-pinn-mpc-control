# 文献核验记录与科学内容精读笔记（Literature Verification & Scientific Notes）

> 核验时间：2026-12-14  
> 核验渠道：CrossRef REST API (`api.crossref.org`)、NCBI PubMed E-utilities (`eutils.ncbi.nlm.nih.gov`)、OpenAlex API (`api.openalex.org`)。  
> 原则：严禁未经验证直接引用，严禁编造 DOI、作者或性能指标；严格区分**真实工程应用**、**实验室/中试实验**、**基于实厂数据的仿真验证**、**基准模型仿真验证**与**理论构想**。

---

## 一、任务书中 3 篇初步候选文献的逐篇核验结果

### 候选文献 1：A physics-informed neural network framework for plant-wide prediction and dynamic control of wastewater treatment
- **核验结论**：✅ **真实存在，元数据与摘要完全核实，采用为核心引用 `[4]`**。
- **CrossRef 权威元数据**：
  - 作者：Wei Dai, Guang-Feng Liu, Jie Ding, Jia-Yi Wang, Chen-hao Cui, Han-Jun Sun, Lu-Yan Zhang, Ji-Wei Pang, Le Zhong, Tong Wu, Shan-Shan Yang
  - 期刊：*Bioresource Technology*, Vol. 460, Article 135275 (2026年11月)
  - DOI：`10.1016/j.biortech.2026.135275` | PMID：`42392374`
- **核实的关键研究设计与结果（来源：PubMed 原始摘要）**：
  - **方法**：构建物理信息神经网络（PINN）代理模型，并与滚动优化闭环耦合用于全厂污染物预测与动态控制。
  - **数据与验证层级**：与 ASM2d 机理模型开展对比分析，属于**机理耦合与仿真优化验证**，并非跨厂全规模工程投运（摘要明确限定适用范围：“under varying influent conditions within the same plant configuration”）。
  - **量化指标**：
    - 10 项关键水质指标的平均决定系数 $R^2 = 0.8860$；
    - 相比 ASM2d 机理模型，在提升预测精度的同时将计算耗时降低约 **786 倍**；
    - 动态滚动优化单次控制参数更新仅需 **0.83 s**；
    - 在满足排放标准前提下实现能耗降低 **40.3%**（基准比较对象为对照组仿真方案）；
    - 生化动力学分析表明性能优势源于对核心反应速率的精准调控。

### 候选文献 2：Adaptive real-time dosing strategy for advanced phosphorus removal using model predictive control and time-series analysis in WWTPs
- **核验结论**：✅ **真实存在，元数据与摘要完全核实，采用为核心引用 `[11]`**。
- **CrossRef 权威元数据**：
  - 作者：Hongbo Liu, Xinyu Li, Yang Chen, Junbo Zhang, Jiao Li, Jiayu Hui, Jiaxi Liu, Wenhui An
  - 期刊：*Water Research*, Vol. 300, Article 125925 (2026年8月)
  - DOI：`10.1016/j.watres.2026.125925` | PMID：`42001571`
- **核实的关键研究设计与结果（来源：PubMed 原始摘要）**：
  - **方法**：面向深度化学除磷过程，构建 **1DCNN-LSTM** 混合深度学习模型预测出水总磷（$\text{TP}_{\text{eff}}$），结合**遗传算法（GA）**在运行约束下求解最优投药量，并引入**带 Smith 预估器（Smith predictor）的模型预测控制（MPC）**补偿过程时间滞后。
  - **数据与验证层级**：**基于全规模污水厂 12 个月实测数据的仿真验证**（摘要原文明确标注：“Simulation results based on 12 months of full-scale WWTP data”），并非在线闭环实厂改造投运——在 PPT 中须明确标注为“基于12个月实厂数据的仿真验证”。
  - **量化指标**：
    - 稳定将出水总磷 $\text{TP}_{\text{eff}}$ 控制在 **0.5 mg/L** 严格限值以下；
    - 与传统控制策略相比，年均药剂消耗降低约 **25%**。

### 候选文献 3：Research on an intelligent precise aeration control system for wastewater treatment based on LSTM models
- **核验结论**：⚠️ **书目存在，但全文与摘要因出版商付费墙无法从开放权威源核实定量指标，故不纳入 PPT 正文定量引用**。
- **CrossRef 权威元数据**：
  - 作者：Qunli Li, Kai Wang, Genevieve Faith Horace, Peiting Jiang, Yanyan Xiong, Fujian Huang, Yong Wang, Wenlai Xu, Ming Zhong
  - 期刊：*Journal of Water Process Engineering*, Vol. 85, Article 109746 (2026年4月)
  - DOI：`10.1016/j.jwpe.2026.109746`
- **不引用的科学理由**：
  - 检索 PubMed 与 OpenAlex 均未收录该文摘要；二次网络摘要不仅未给出可核验的实验类型（仿真 vs. 实厂）和节能数据，且作者姓名存在明显转述错误（如将 Peiting Jiang、Yanyan Xiong、Fujian Huang、Wenlai Xu 误写为不同姓名）。
  - 遵循“如果无法验证，不得引用具体数字或编造性能提升比例”的学术诚信底线，本文仅作核验记录，PPT 主体采用已完整核实原始摘要的 *Water Research*、*ES&T*、*Bioresource Technology* 权威论文。

---

## 二、补充检索并核实的核心权威文献（2023–2026）

### （一）技术一：机理与数据融合的水质预测与时间滞后建模

1. **Di Bella, Raissi, Santoro & Roccaro (2026), *Water Research*, 293, 125449** (`[6]`, PMID: 41638108)
   - **地位**：PINN 提出者 Maziar Raissi 共同撰写的 2014–2024 年水与废水系统 PINN 权威评述综述。
   - **核心结论**：
     - 优势：较标准神经网络减少 **3–30 倍**训练数据需求；在分布偏移与外推区保持物理一致性；擅长反问题（参数率定、系统辨识）与部分观测场景。
     - 关键局限：依赖良定（well-posed）控制方程；难以处理含离散元件的复杂管网/工艺系统；在**刚性（stiff）或多尺度偏微分方程**上收敛困难；缺乏成熟的**不确定性量化（UQ）**框架。
     - 定位：PINN 是连接机理模型与数据驱动模型的**互补工具**，而非替代传统数值求解器。

2. **Li et al. (2027, online 2026), *Water Research*, 309, 127262** (`[5]`, PMID: 42994239)
   - **类型**：基准仿真验证（Benchmark Simulation Model No. 2, BSM2）。
   - **核心创新**：物理信息时间卷积网络（PI-TCN），设置辅助过程状态轨迹分支表征有机物降解、硝化、反硝化等潜状态，引入 ASM 启发的**质量守恒、动力学残差和弱监督软约束**。
   - **量化指标**：COD 预测 $R^2 = 0.9031$，TN 预测 $R^2 = 0.9854$，误差指标较纯数据驱动 TCN 降低 **14.31%–23.06%**。
   - **科学审慎点**：作者明确指出辅助潜状态代表物理受约束的不可辨识潜变量，而非真实 ASM 状态的直接重构。

3. **Song et al. (2025), *Water Research*, 282, 123772** (`[10]`, PMID: 40334380)
   - **类型**：**3 座全规模污水厂 1 年运行实测数据**验证 + 强化学习曝气控制验证。
   - **核心结论**：连续时间神经常微分方程（Neural ODEs）实现 $R^2 > 0.95$，计算开销较离散时间模型降低 **95%**，内存占用从 111.88–12,484.59 MB 降至 17.74–50.92 MB，在高达 **30% 数据缺失**条件下保持鲁棒；与强化学习结合后曝气能耗较开环控制降低 **21.9%**。

4. **Chen et al. (2024), *Water Research*, 266, 122337** (`[18]`, PMID: 39216130) & **Wang et al. (2022), *J. Environ. Manage.*, 302, 114020** (`[8]`, PMID: 34731713)
   - **时滞建模实证**：
     - Wang et al. (2022) 在真实污水厂出水预测中引入水力停留时间滞后对齐（**HRT = 18 h**）与工艺参数（DO、回流比、MLSS），COD/TN/TP 的 $R^2$ 达 0.92/0.93/0.99；
     - Chen et al. (2024) 在全规模污水厂构建过程时滞仿真增强机器学习模型（PTLS-ML，训练集 $R^2=0.94$、测试集 $R^2=0.79$），诊断总氮超标风险并开展出水质量-运行成本-温室气体多目标优化。

---

### （二）技术二：人工智能驱动的精准除磷投药与工程应用

5. **Väänänen et al. (2023), *Water Science & Technology*, 87(3), 555–570** (`[15]`, PMID: 36789703)
   - **类型**：**真实全规模工程应用**（芬兰 Nenäinniemi 污水处理厂深度除磷盘式过滤系统）。
   - **核心效果**：结合在线浊度与磷分析仪实施前馈+反馈自动加药控制，与人工手动调节相比，**混凝剂投加量降低 70%（约 100 t/yr）**，**高分子絮凝剂降低 36%（约 1.4 t/yr）**，同时出水 TP 与 TSS 浓度降低 **20%–30%**。
   - **对比说明**：其 70% 降幅的基准是“人工手动调节”，而 Liu et al. (2026) 的 ~25% 降幅基准是“传统自动控制策略”——PPT 中明确区分不同研究的对照基准与验证层级，绝不混比。

6. **Sun et al. (2024), *Chemosphere*, 351, 141154** (`[16]`, PMID: 38211785)
   - **类型**：基于全规模小型污水厂（监测信息不完整）数据的概念设计与验证。
   - **核心效果**：串联 LightGBM 预警模型（准确率 0.92）与集成投票投药模型（准确率 0.76），88.1% 出水维持在 TP 限值以下，**过量投药比例从 61.3% 降至 12.1%**。

7. **An et al. (2026), *Environmental Science & Technology*, 60(48), 34944–34961** (`[17]`, PMID: 43124062)
   - **类型**：全规模污水厂运行数据 + 因果情景分析。
   - **核心创新**：Phys-VMD-BiTCN-iTransformer 融入 7 项 ASM2d 机理特征，并结合双重机器学习（DML）由相关性走向因果性；识别好氧池溶解氧（AT1 DO）与水解池氧化还原电位（HT1 ORP）为出水 TP 波动主因，情景分析中 8 级分段调控使 TP 达标率从 **36.1% 提升至 58.7%**。

8. **Ping et al. (2024), *Science of the Total Environment*, 913, 169641** (`[13]`, PMID: 38159765) & **Szabó et al. (2008), *Water Environment Research*, 80(5), 407–416** (`[12]`)
   - **化学除磷机理实证**：
     - Szabó et al. (2008) 阐明铝盐/铁盐化学除磷不仅涉及化学计量沉淀（$\text{AlPO}_4 / \text{FePO}_4$），更受金属氢氧化物吸附/共沉淀、快速混合强度（$G$ 值）、pH（铝盐最佳约 5.5–7.0，铁盐 4.5–7.0）及碱度消耗支配，达到低残留 TP（$<0.5\text{ mg/L}$）时需显著高于 1:1 化学计量的摩尔比（Me/P 常需 1.5–3.0 以上），呈强烈边际递减非线性；
     - Ping et al. (2024) 调查上海 8 座全规模污水厂（生物除磷+铝盐化学除磷），实测 **83.8%–98.9%** 磷转移至污泥，其中活性污泥中化学磷沉淀占 **84.3%**（主要为晶态 $\text{AlPO}_4$ 与无定形铁磷化合物 FePs）。

---

## 三、科学性与边界声明（供 PPT 撰写严格遵守）

1. **技术定位准确**：PINN 是融入质量守恒/动力学约束的预测建模范式，MPC 是带约束滚动优化控制框架，二者均不替代水处理生化/物化反应工艺本身，而是建立在环境工程机理之上的预测与决策工具。
2. **数据来源严禁混用**：
   - 真实全规模工程数据（Väänänen et al., 2023; Ping et al., 2024; Song et al., 2025 运行数据）
   - 基于实厂数据的仿真/情景验证（Liu et al., 2026; Sun et al., 2024; An et al., 2026）
   - 机理基准仿真验证（Dai et al., 2026; Li et al., 2026/2027）
   - 自主搭建的简化教学仿真模型（第四章 P13–P15，明确标注为教学研究用连续流化学除磷代理模型）
   - 概念性研究展望（第五章 P17 可信决策智能体，明确标注为未来架构构想）
