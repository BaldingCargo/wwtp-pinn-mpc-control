"""
1. Refine lab_cover_bg.png aura softness to match user's group-meeting slide 1 even more faithfully.
2. Prepare crisp, lossless panel crops of select multi-panel open-access journal figures
   (NEVER modifying data, keeping panel labels intact, for crystal-clear slide legibility):
     - wrx2024_fig2_AB.png    : Water Research X (2024) Fig. 2 Panels A (PINN) & B (Serial/Parallel Hybrid)
     - npj2025_fig1_ab.png    : npj Clean Water (2025) Fig. 1 Panels a (Knowledge Loss) & b (Process Flow)
     - npj2025_fig5_dosing.png: npj Clean Water (2025) Fig. 5 Panels a, c, d, e, f, g (Shock & PAC Cost Reduction)
     - npj2026_phos_lag.png   : npj Clean Water (2026) Fig. 2 Panels a (Temporal Lag Autocorrelation) & c (Leakage)
3. Re-render our analytical & Chapter 4 Python simulation figures in crisp Lab Royal-Blue (#0A4A94)
   + Environmental Teal (#1B7A6E) on Pure White (#FFFFFF) to harmonize seamlessly with the lab template!
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gamma as gamma_dist
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
JFIG = ROOT / "figures" / "journal_figures"
CROP = JFIG / "cropped"
CROP.mkdir(parents=True, exist_ok=True)
LAB_FIG = ROOT / "figures" / "lab_style"
LAB_FIG.mkdir(parents=True, exist_ok=True)
SIM_RES = ROOT / "simulation" / "results"

# Lab Group-Meeting Template Academic Blue Palette
WHITE      = "#FFFFFF"
SOFT_BG    = "#F7FAFD"
TINT_BLUE  = "#EDF4FB"
TINT_TEAL  = "#E9F5F3"
TINT_AMBER = "#FDF3EA"
TINT_RED   = "#FCEEEE"

NAVY       = "#0A4A94"   # Exact lab template royal navy
STEEL      = "#2B6CB0"
TEAL       = "#1B7A6E"
TEAL_LIGHT = "#4FA397"
AMBER      = "#C06C2B"
RED        = "#C0392B"
INK        = "#1A2433"
GRAY       = "#475569"
MUTED      = "#64748B"
BORDER     = "#CBD5E1"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.edgecolor"] = "#94A3B8"
plt.rcParams["axes.linewidth"] = 0.9


def crop_journal_panels():
    # 1. Water Research X (2024) Fig. 2 -> Panels A & B (top 57.5% of image: PINN + Serial/Parallel Hybrid)
    im = Image.open(JFIG / "wrx2024_gr2.jpg")
    w, h = im.size
    im.crop((0, 0, w, int(h * 0.546))).save(CROP / "wrx2024_fig2_AB.png")
    print(f"Cropped wrx2024_fig2_AB.png ({w}x{int(h*0.546)})")

    # 2. npj Clean Water (2025) Fig. 1 -> Panels a & b (top 65.2%: Knowledge-embedded Loss + Full Process Flow)
    im = Image.open(JFIG / "npj2025_know_fig1.png")
    w, h = im.size
    im.crop((0, 0, w, int(h * 0.654))).save(CROP / "npj2025_fig1_ab.png")
    print(f"Cropped npj2025_fig1_ab.png ({w}x{int(h*0.654)})")

    # 3. npj Clean Water (2025) Fig. 5 -> Top 79.0% (Panels a-g: Shock, Effluent stability, PAC dose & cost reduction!)
    im = Image.open(JFIG / "npj2025_know_fig5.png")
    w, h = im.size
    im.crop((0, 0, w, int(h * 0.790))).save(CROP / "npj2025_fig5_ag.png")
    print(f"Cropped npj2025_fig5_ag.png ({w}x{int(h*0.790)})")

    # 4. npj Clean Water (2026) Phosphate SCADA Fig. 2 -> Left column (Panels a: Autocorrelation vs Lag + c: Temporal Leakage)
    im = Image.open(JFIG / "phos_pdf" / "p4_img1.png")
    w, h = im.size
    im.crop((0, 0, int(w * 0.495), h)).save(CROP / "npj2026_phos_fig2_ac.png")
    print(f"Cropped npj2026_phos_fig2_ac.png ({int(w*0.495)}x{h})")


def soften_cover_bg():
    """Make the cover aura slightly softer and silkier to match user's Slide 1 template."""
    W, H = 2666, 1500
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = x / W, y / H

    top_band = np.exp(-((yn - 0.0) / 0.22) ** 2) * (0.78 - 0.30 * np.exp(-((xn - 0.5) / 0.34) ** 2))
    bot_left = np.exp(-(((yn - 0.95 + 0.14 * xn) / 0.16) ** 2)) * np.clip(1.05 - xn * 1.15, 0.0, 1.0)
    bot_right = np.exp(-(((yn - 0.93 + 0.22 * (1.0 - xn)) / 0.18) ** 2)) * np.clip(xn * 1.25 - 0.20, 0.0, 1.0)
    wave_top = np.exp(-(((yn - 0.11 - 0.04 * np.sin(xn * 3.0 + 0.3)) / 0.09) ** 2)) * 0.36
    wave_bot = np.exp(-(((yn - 0.87 - 0.04 * np.cos(xn * 2.6)) / 0.08) ** 2)) * 0.40

    blue_i = np.clip(top_band * 0.72 + bot_left * 0.78 + bot_right * 0.82 + wave_top * 0.30 + wave_bot * 0.35, 0.0, 1.0)
    r_c = np.sqrt(((xn - 0.50) * 1.32) ** 2 + ((yn - 0.50) * 1.0) ** 2)
    halo = np.exp(-((r_c / 0.44) ** 2.2))
    blue_i = blue_i * (1.0 - 0.86 * halo)

    # Very subtle silky translucent concentric rings
    ring = np.exp(-(((r_c - 0.42) / 0.035) ** 2)) * 0.06
    r = 251.0 * (1.0 - blue_i) + 135.0 * blue_i + 255.0 * ring * 0.12
    g = 253.0 * (1.0 - blue_i) + 194.0 * blue_i + 255.0 * ring * 0.12
    b = 255.0 * (1.0 - blue_i) + 240.0 * blue_i + 255.0 * ring * 0.12

    rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(ROOT / "assets" / "lab_cover_bg.png")
    print("Refined lab_cover_bg.png")


def make_lab_rtd_curve():
    """Analytical Danckwerts RTD curves E(tau) in clean Lab Royal-Blue & White style."""
    fig, ax = plt.subplots(figsize=(5.8, 3.65))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(SOFT_BG)
    HRT = 2.0
    tau = np.linspace(0.001, 6.0, 500)
    E1 = gamma_dist.pdf(tau, a=1, scale=HRT / 1)
    E3 = gamma_dist.pdf(tau, a=3, scale=HRT / 3)
    E8 = gamma_dist.pdf(tau, a=8, scale=HRT / 8)

    ax.plot(tau, E1, color=AMBER, lw=2.0, ls="--", label="理想全混流 CSTR (N=1)：短路显著、拖尾长")
    ax.fill_between(tau, 0, E3, color=NAVY, alpha=0.14)
    ax.plot(tau, E3, color=NAVY, lw=2.4, label="典型实际反应池 N-CSTR (N=3)：非理想混合")
    ax.plot(tau, E8, color=TEAL, lw=2.0, ls="-.", label="近推流多格室 (N=8)：离散度较小")
    ax.annotate("", xy=(HRT, 1.04), xytext=(HRT, 0.0),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.0))
    ax.text(HRT - 0.12, 0.96, "理想推流 PFR\n$\\delta(\\tau - \\mathrm{HRT})$\n(HRT = 2.0 h)",
            fontsize=7.7, fontweight="bold", color=RED, va="top", ha="right")
    ax.annotate("历史进水 (t-τ) 按权重\nE(τ)dτ 叠加贡献出水",
                xy=(1.55, float(gamma_dist.pdf(1.55, a=3, scale=HRT / 3))),
                xytext=(3.45, 0.56),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
                fontsize=7.9, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec=NAVY, lw=0.8))

    ax.set_title("解析停留时间分布 $E(\\tau)$（Danckwerts 多釜串联理论，HRT = 2.0 h）",
                 fontsize=9.2, fontweight="bold", color=INK, loc="left", pad=6)
    ax.set_xlabel("停留时间 $\\tau$ (h)", fontsize=8.5, color=GRAY)
    ax.set_ylabel("停留时间分布密度 $E(\\tau)$ ($\\mathrm{h}^{-1}$)", fontsize=8.5, color=GRAY)
    ax.set_xlim(0, 6.0)
    ax.set_ylim(0, 1.14)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.3, facecolor=WHITE, edgecolor=BORDER)
    ax.tick_params(labelsize=8.1)
    fig.savefig(LAB_FIG / "lab_rtd_curve.png", dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved lab_rtd_curve.png")


def make_lab_mep_curve():
    """Nonlinear Al/P_in molar ratio vs residual TP curve in Lab Blue/Teal style."""
    fig, ax = plt.subplots(figsize=(6.1, 2.75))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(SOFT_BG)
    u_grid = np.linspace(0.2, 16.0, 200)

    def steady_C(cin, u):
        def f(c):
            ce = max(c - 0.08, 0.0)
            r = 9.5 * (ce / (0.55 + ce)) * (u**1.2 / (5.5**1.2 + u**1.2))
            return 0.5 * (cin - c) - r
        return brentq(f, 0.08, cin)

    for cin, col, ls, lbl in [
        (2.0, TEAL,  "-",  "中低进水 TP = 2.0 mg/L"),
        (3.5, NAVY,  "--", "中高进水 TP = 3.5 mg/L"),
        (5.0, AMBER, "-.", "冲击进水 TP = 5.0 mg/L"),
    ]:
        c_res = np.array([steady_C(cin, u) for u in u_grid])
        me_p = (u_grid / 26.9815) / (cin / 30.9738)
        mask = me_p <= 4.5
        ax.plot(me_p[mask], c_res[mask], color=col, lw=2.1, ls=ls, label=lbl)

    ax.axhline(0.50, color=RED, ls=":", lw=1.5, label="一级A限值 (0.50 mg/L)")
    ax.axvline(1.0, color=MUTED, ls="--", lw=1.0)
    ax.text(1.05, 3.6, "化学计量\nAl:P = 1:1", fontsize=7.6, color=MUTED)
    ax.axvspan(2.6, 4.5, color=AMBER, alpha=0.10)
    ax.text(3.55, 1.35, "低浓度边际递减区\n过量加药→产泥与碱度损耗", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=AMBER,
            bbox=dict(boxstyle="round,pad=0.22", fc=WHITE, ec=AMBER, lw=0.8))
    ax.set_title("铝盐投加摩尔比（Al/P_in）与残余出水 TP 的非线性边际递减规律（Szabó et al., 2008 机理）",
                 fontsize=8.6, fontweight="bold", color=INK, loc="left", pad=5)
    ax.set_xlabel("金属盐投加摩尔比 Al / P_in (mol/mol)", fontsize=8.3, color=GRAY)
    ax.set_ylabel("残余 TP (mg/L)", fontsize=8.3, color=GRAY)
    ax.set_xlim(0, 4.5)
    ax.set_ylim(0, 4.5)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.1, facecolor=WHITE, edgecolor=BORDER)
    ax.tick_params(labelsize=8.0)
    fig.savefig(LAB_FIG / "lab_mep_curve.png", dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved lab_mep_curve.png")


def make_lab_mpc_receding():
    """MPC Receding Horizon schematic in clean Lab Royal-Blue & White style."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 4.95), sharex=True, gridspec_kw={"height_ratios": [1.22, 1.0], "hspace": 0.14})
    fig.patch.set_facecolor(WHITE)

    t_past = np.linspace(-4, 0, 40)
    t_fut = np.linspace(0, 8, 80)
    c_past = 0.36 + 0.018 * (t_past + 4) + 0.008 * np.sin(2.5 * t_past)
    c0 = c_past[-1]
    c_nocheck = c0 + 0.22 * np.sin(np.pi * t_fut / 9.0) ** 1.15
    c_overdose = c0 - 0.14 * (1 - np.exp(-0.55 * t_fut))
    c_opt = c0 + 0.055 * np.sin(np.pi * t_fut / 8.0) * np.exp(-0.08 * t_fut)

    ax1.set_facecolor(SOFT_BG)
    ax1.axvspan(0, 8, color=NAVY, alpha=0.06)
    ax1.axvline(0, color=INK, lw=1.5)
    ax1.axhline(0.50, color=RED, lw=1.5, ls="--", label="排放上限 $C_{\\mathrm{limit}} = 0.50\\,\\mathrm{mg/L}$")
    ax1.axhline(0.445, color=AMBER, lw=1.1, ls=":", label="安全预警线 $C_{\\mathrm{safe}} = 0.445\\,\\mathrm{mg/L}$")
    ax1.plot(t_past, c_past, color=INK, lw=2.2, label="历史实测出水 $C(t)$")
    ax1.plot(t_fut, c_nocheck, color=RED, lw=1.8, ls="-.", label="不提前加药轨迹（超标风险）")
    ax1.plot(t_fut, c_overdose, color=AMBER, lw=1.6, ls=":", label="保守过量方案（药耗过高）")
    ax1.plot(t_fut, c_opt, color=NAVY, lw=2.5, label="MPC 最优预测轨迹 $\\hat{C}(k+i|k)$")
    ax1.scatter([0], [c0], color=INK, s=42, zorder=6)
    ax1.annotate("", xy=(8.0, 0.675), xytext=(0.0, 0.675), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.4))
    ax1.text(4.0, 0.688, "预测时域 $N_p$（8 步 = 2.0 h）", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=NAVY)
    ax1.text(-2.0, 0.688, "历史观测", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=GRAY)
    ax1.text(-0.18, 0.56, "当前时刻 k", ha="right", fontsize=8.0, fontweight="bold", color=INK)
    ax1.set_ylabel("出水总磷 TP\n(mg/L)", fontsize=8.6, color=INK)
    ax1.set_ylim(0.22, 0.74)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=7.1, ncol=2, facecolor=WHITE, edgecolor=BORDER)
    ax1.set_title("模型预测控制（MPC）滚动优化原理：多步预测、约束寻优与单步执行",
                  fontsize=9.6, fontweight="bold", color=INK, loc="left", pad=6)

    ax2.set_facecolor(SOFT_BG)
    ax2.axvspan(0, 4, color=TEAL, alpha=0.09)
    ax2.axvline(0, color=INK, lw=1.5)
    ax2.axvline(4, color=TEAL, lw=1.2, ls="--")
    tp_u = np.array([-4, -3, -2, -1, 0])
    u_past = np.array([3.6, 3.8, 4.1, 4.6, 5.2])
    tf_u = np.array([0, 1, 2, 3, 4, 8])
    u_plan = np.array([8.4, 11.2, 10.6, 9.2, 9.2, 9.2])
    ax2.step(tp_u, u_past, where="post", color=INK, lw=2.1, label="历史已执行投药量 $u$")
    ax2.step(tf_u, u_plan, where="post", color=STEEL, lw=2.0, ls="--", label="优化候选序列 $u^*(k+i|k)$")
    ax2.fill_between([0, 1], 0, [8.4, 8.4], color=NAVY, alpha=0.25, label="仅执行第 1 步 $u^*(k|k)$（滚动重算）")
    ax2.plot([0, 1], [8.4, 8.4], color=NAVY, lw=3.0)
    ax2.axhline(18.0, color=RED, ls=":", lw=1.1)
    ax2.text(6.1, 15.8, "执行器约束：$u_{\\min} \\leq u \\leq u_{\\max}$\n速率约束：$|\\Delta u| \\leq \\Delta u_{\\max}$",
             ha="center", va="center", fontsize=7.6, color=INK,
             bbox=dict(boxstyle="round,pad=0.22", fc=WHITE, ec=BORDER))
    ax2.annotate("", xy=(4.0, 13.8), xytext=(0.0, 13.8), arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.4))
    ax2.text(2.0, 14.3, "控制时域 $N_c$", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL)
    ax2.set_ylabel("投药量 u\n(mg Al/L)", fontsize=8.6, color=INK)
    ax2.set_xlabel("离散控制步长（相对当前时刻 k，每步 Δt_c = 15 min）", fontsize=8.6, color=GRAY)
    ax2.set_xlim(-4, 8)
    ax2.set_ylim(0, 18.8)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.2, facecolor=WHITE, edgecolor=BORDER)
    ax1.tick_params(labelsize=8.2)
    ax2.tick_params(labelsize=8.2)
    fig.savefig(LAB_FIG / "lab_mpc_receding.png", dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved lab_mpc_receding.png")


def make_lab_sim_baseline():
    """Chapter 4 baseline 6-panel simulation plot in wide 16:9 Lab Royal-Blue / Teal / Amber style."""
    df = pd.read_csv(SIM_RES / "baseline_simulation.csv")
    with open(SIM_RES / "baseline_summary.json", encoding="utf-8") as f:
        summ = json.load(f)
    t = df["time_h"].values
    load = df["Q_m3_h"].values * df["C_in_mg_L"].values / 1000.0

    fig = plt.figure(figsize=(13.6, 3.88))
    fig.patch.set_facecolor(WHITE)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.42, 1.42, 0.92], hspace=0.46, wspace=0.38)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(SOFT_BG)
    ax1.fill_between(t, 0, load, color=STEEL, alpha=0.18)
    l1, = ax1.plot(t, load, color=NAVY, lw=2.0, label="进水磷负荷 Q·C_in (kg P/h)")
    ax1.set_ylabel("进水磷负荷 (kg P/h)", fontsize=8.3, color=NAVY)
    ax1.set_ylim(0, 8.8); ax1.set_xlim(0, 48); ax1.grid(True, ls=":", alpha=0.45)
    ax1_r = ax1.twinx()
    l2, = ax1_r.plot(t, df["C_in_mg_L"], color=AMBER, lw=1.4, ls="--", label="进水浓度 C_in (mg/L)")
    ax1_r.set_ylabel("进水 TP (mg/L)", fontsize=8.3, color=AMBER); ax1_r.set_ylim(0, 6.6)
    ax1.set_title("(a) 48 h 动态进水磷负荷与双冲击扰动", fontsize=9.2, fontweight="bold", color=INK, loc="left", pad=4)
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper left", fontsize=7.0, facecolor=WHITE)
    ax1.text(18.8, 5.10, "冲击 1", ha="center", fontsize=7.6, fontweight="bold", color=RED)
    ax1.text(40.2, 7.55, "冲击 2", ha="center", fontsize=7.6, fontweight="bold", color=RED)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(SOFT_BG)
    ax2.axhline(0.50, color=RED, lw=1.5, ls="--", label="一级A限值 (0.50 mg/L)")
    ax2.plot(t, df["C_eff_Fixed"], color=AMBER, lw=1.6, ls="-.", label="A: 固定投药")
    ax2.plot(t, df["C_eff_Feedback_PI"], color=STEEL, lw=1.8, label="B: 反馈 PI")
    ax2.plot(t, df["C_eff_MPC"], color=TEAL, lw=2.2, label="C: 预测优化 MPC")
    ax2.fill_between(t, 0.50, df["C_eff_Feedback_PI"], where=df["C_eff_Feedback_PI"] > 0.50, color=RED, alpha=0.18)
    ax2.set_title("(b) 三种策略出水总磷浓度动态响应", fontsize=9.2, fontweight="bold", color=INK, loc="left", pad=5)
    ax2.set_ylabel("出水 TP (mg/L)", fontsize=8.4, color=INK); ax2.set_xlim(0, 48); ax2.set_ylim(0.08, 0.82)
    ax2.grid(True, ls=":", alpha=0.45); ax2.legend(loc="upper left", fontsize=7.0, ncol=2, facecolor=WHITE)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(SOFT_BG)
    ax3.plot(t, df["u_Fixed"], color=AMBER, lw=1.7, ls="-.", label="A: 固定投药 (8.71 mg/L)")
    ax3.plot(t, df["u_Feedback_PI"], color=STEEL, lw=1.7, label="B: 反馈 PI (滞后尖峰)")
    ax3.plot(t, df["u_MPC"], color=TEAL, lw=2.1, label="C: 预测优化 MPC (前瞻平滑)")
    ax3.axhline(18.0, color=RED, ls=":", lw=1.1)
    ax3.text(47.3, 18.5, "泵上限 18.0 mg/L", ha="right", fontsize=7.0, color=RED, fontweight="bold")
    ax3.set_title("(c) 混凝剂实时投加量 u(t) 动态对比", fontsize=9.2, fontweight="bold", color=INK, loc="left", pad=5)
    ax3.set_xlabel("运行时间 (h)", fontsize=8.4, color=GRAY); ax3.set_ylabel("投药量 (mg Al/L)", fontsize=8.4, color=INK)
    ax3.set_xlim(0, 48); ax3.set_ylim(0, 20.6); ax3.grid(True, ls=":", alpha=0.45)
    ax3.legend(loc="upper left", fontsize=7.0, facecolor=WHITE)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(SOFT_BG)
    ax4.plot(t, df["cum_chem_Fixed"], color=AMBER, lw=1.9, ls="-.", label=f"A: 固定投药 ({summ['strategies']['Fixed']['total_chem_kg_Al']:.1f} kg)")
    ax4.plot(t, df["cum_chem_Feedback_PI"], color=STEEL, lw=1.9, label=f"B: 反馈 PI ({summ['strategies']['Feedback_PI']['total_chem_kg_Al']:.1f} kg)")
    ax4.plot(t, df["cum_chem_MPC"], color=TEAL, lw=2.3, label=f"C: MPC ({summ['strategies']['MPC']['total_chem_kg_Al']:.1f} kg)")
    ax4.fill_between(t, df["cum_chem_MPC"], df["cum_chem_Fixed"], color=TEAL, alpha=0.11)
    ax4.annotate(
        f"较固定投药节药 {summ['comparisons']['MPC_vs_Fixed_chem_saving_pct']:.1f}%\n较反馈 PI 节药 {summ['comparisons']['MPC_vs_PI_chem_saving_pct']:.1f}%",
        xy=(46.5, summ["strategies"]["MPC"]["total_chem_kg_Al"]), xytext=(24.5, 55),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        fontsize=7.6, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec=TEAL, lw=0.8)
    )
    ax4.set_title("(d) 48 h 累计铝盐药剂消耗量对比", fontsize=9.2, fontweight="bold", color=INK, loc="left", pad=5)
    ax4.set_xlabel("运行时间 (h)", fontsize=8.4, color=GRAY); ax4.set_ylabel("累计药耗 (kg Al)", fontsize=8.4, color=INK)
    ax4.set_xlim(0, 48); ax4.set_ylim(0, 480); ax4.grid(True, ls=":", alpha=0.45)
    ax4.legend(loc="upper left", fontsize=7.1, facecolor=WHITE)

    strats = ["固定投药", "反馈 PI", "MPC"]
    keys = ["Fixed", "Feedback_PI", "MPC"]
    cols = [AMBER, STEEL, TEAL]
    ax5 = fig.add_subplot(gs[0, 2])
    ax5.set_facecolor(SOFT_BG)
    exc_h = [summ["strategies"][k]["exceed_hours"] for k in keys]
    bars = ax5.bar(strats, exc_h, color=cols, width=0.52, edgecolor=INK, lw=0.7)
    for b, v in zip(bars, exc_h):
        ax5.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v:.2f} h", ha="center", va="bottom",
                 fontsize=8.1, fontweight="bold", color=INK)
    ax5.set_title("(e) 累计超标时长 (>0.50)", fontsize=9.2, fontweight="bold", color=INK, loc="left", pad=5)
    ax5.set_ylabel("超标时长 (h)", fontsize=8.3, color=INK); ax5.set_ylim(0, 9.2); ax5.grid(True, axis="y", ls=":", alpha=0.45)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(SOFT_BG)
    means = [summ["strategies"][k]["mean_C_eff_mg_L"] for k in keys]
    stds = [summ["strategies"][k]["std_C_eff_mg_L"] for k in keys]
    bars6 = ax6.bar(strats, means, yerr=stds, capsize=4, color=cols, width=0.52,
                    edgecolor=INK, lw=0.7, error_kw=dict(ecolor=INK, lw=1.1))
    ax6.axhline(0.50, color=RED, ls="--", lw=1.3)
    for b, m, s in zip(bars6, means, stds):
        y_txt = max(m + s + 0.025, 0.525 if m > 0.40 else m + s + 0.025)
        ax6.text(b.get_x() + b.get_width() / 2, y_txt, f"{m:.3f}\n±{s:.3f}",
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=INK)
    ax6.set_title("(f) 出水均浓度 ± 标准差", fontsize=9.2, fontweight="bold", color=INK, loc="left", pad=5)
    ax6.set_ylabel("出水 TP (mg/L)", fontsize=8.3, color=INK); ax6.set_ylim(0, 0.70); ax6.grid(True, axis="y", ls=":", alpha=0.45)

    for a in [ax1, ax1_r, ax2, ax3, ax4, ax5, ax6]:
        a.tick_params(labelsize=7.8)
    fig.savefig(LAB_FIG / "lab_sim_baseline.png", dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved lab_sim_baseline.png")


def make_lab_sim_sensitivity():
    """Chapter 4 4-panel sensitivity plot in wide 16:9 Lab Royal-Blue / Teal / Amber style."""
    df_hrt = pd.read_csv(SIM_RES / "sensitivity_hrt.csv")
    df_shk = pd.read_csv(SIM_RES / "sensitivity_shock.csv")
    df_noi = pd.read_csv(SIM_RES / "sensitivity_noise.csv")
    df_mis = pd.read_csv(SIM_RES / "sensitivity_mismatch.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 3.92), gridspec_kw={"hspace": 0.50, "wspace": 0.24})
    fig.patch.set_facecolor(WHITE)
    style_map = {
        "Fixed":       ("A: 固定投药", AMBER, "s", "-."),
        "Feedback_PI": ("B: 反馈 PI",  STEEL, "^", "--"),
        "MPC":         ("C: 预测 MPC", TEAL,  "o", "-"),
    }

    ax = axes[0, 0]; ax.set_facecolor(SOFT_BG)
    for strat, (lbl, col, mk, ls) in style_map.items():
        sub = df_hrt[df_hrt["Strategy"] == strat]
        ax.plot(sub["HRT_h"], sub["exceed_hours"], color=col, marker=mk, ls=ls, lw=2.0, ms=5.5, label=lbl)
    ax.axvspan(0.9, 1.55, color=RED, alpha=0.09)
    ax.text(1.60, 13.7, "← 水力容量饱和区", ha="left", va="center", fontsize=7.4, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec=RED, lw=0.7))
    ax.annotate("HRT ≥ 3.0 h:\nMPC 零超标且节药>32%", xy=(3.0, 0.0), xytext=(2.55, 4.8),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=7.5, fontweight="bold", color=TEAL,
                bbox=dict(boxstyle="round,pad=0.2", fc=WHITE, ec=TEAL, lw=0.8))
    ax.set_title("(a) 水力停留时间（HRT）对超标时长的影响", fontsize=9.3, fontweight="bold", color=INK, loc="left", pad=5)
    ax.set_xlabel("名义水力停留时间 HRT (h)", fontsize=8.4, color=GRAY); ax.set_ylabel("48 h 累计超标时长 (h)", fontsize=8.4, color=INK)
    ax.set_xlim(0.9, 4.15); ax.set_ylim(-0.6, 14.8); ax.grid(True, ls=":", alpha=0.45); ax.legend(loc="upper right", fontsize=7.3, facecolor=WHITE)

    ax = axes[0, 1]; ax.set_facecolor(SOFT_BG)
    for strat, (lbl, col, mk, ls) in style_map.items():
        sub = df_shk[df_shk["Strategy"] == strat]
        ax.plot(sub["Shock_Scale"], sub["total_chem_kg_Al"], color=col, marker=mk, ls=ls, lw=2.0, ms=5.5, label=lbl)
    ax.annotate("冲击增大至 1.5× 时：\nMPC 药耗仅为固定投药 42.5%\n但受泵上限约束仍有 6.0 h 超标",
                xy=(1.5, 345.06), xytext=(0.74, 670), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
                fontsize=7.1, fontweight="bold", color=INK, bbox=dict(boxstyle="round,pad=0.22", fc=WHITE, ec=BORDER))
    ax.set_title("(b) 进水冲击强度倍数对累计药耗的影响", fontsize=9.3, fontweight="bold", color=INK, loc="left", pad=5)
    ax.set_xlabel("进水冲击强度倍数（1.0 = 基准冲击）", fontsize=8.4, color=GRAY); ax.set_ylabel("48 h 累计药耗 (kg Al)", fontsize=8.4, color=INK)
    ax.set_ylim(100, 920); ax.grid(True, ls=":", alpha=0.45); ax.legend(loc="upper left", fontsize=7.3, facecolor=WHITE)

    ax = axes[1, 0]; ax.set_facecolor(SOFT_BG)
    for strat, (lbl, col, mk, ls) in style_map.items():
        sub = df_noi[df_noi["Strategy"] == strat]
        ax.plot(sub["Noise_mg_L"], sub["exceed_hours"], color=col, marker=mk, ls=ls, lw=2.0, ms=5.5, label=lbl)
    ax.annotate("高噪声 (σ=0.12) 下：\nMPC 贴边运行导致超标升至 5.33 h\n凸显在线仪表维护与滤波关键性",
                xy=(0.12, 5.33), xytext=(0.025, 2.35), arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
                fontsize=7.3, fontweight="bold", color=RED, bbox=dict(boxstyle="round,pad=0.22", fc=WHITE, ec=RED, lw=0.8))
    ax.set_title("(c) 在线 TP 传感器测量噪声敏感性（暴露 MPC 边界脆弱性）", fontsize=9.3, fontweight="bold", color=INK, loc="left", pad=5)
    ax.set_xlabel("传感器高斯噪声标准差 σ (mg/L)", fontsize=8.4, color=GRAY); ax.set_ylabel("48 h 累计超标时长 (h)", fontsize=8.4, color=INK)
    ax.set_ylim(0.5, 9.0); ax.grid(True, ls=":", alpha=0.45); ax.legend(loc="upper left", fontsize=7.3, facecolor=WHITE)

    ax = axes[1, 1]; ax.set_facecolor(SOFT_BG)
    sub_m = df_mis[df_mis["Strategy"] == "MPC"]
    x_err = sub_m["Model_kmax_Err_pct"].values
    l1, = ax.plot(x_err, sub_m["exceed_hours"], color=RED, marker="o", lw=2.2, ms=6, label="MPC 超标时长 (h)")
    ax.set_ylabel("MPC 超标时长 (h)", fontsize=8.4, color=RED); ax.set_ylim(0.8, 3.4); ax.axvline(0, color=MUTED, ls=":", lw=1.1)
    ax_r = ax.twinx()
    l2, = ax_r.plot(x_err, sub_m["total_chem_kg_Al"], color=NAVY, marker="s", ls="--", lw=2.0, ms=5.5, label="MPC 累计药耗 (kg Al)")
    ax_r.set_ylabel("MPC 累计药耗 (kg Al)", fontsize=8.4, color=NAVY); ax_r.set_ylim(255, 298)
    ax.text(-22, 2.95, "保守失配(-30%)\n药耗+6.7%，合规稳健", ha="center", fontsize=7.3, color=TEAL, fontweight="bold")
    ax.text(20, 2.95, "乐观失配(+30%)\n欠投药，超标增69%", ha="center", fontsize=7.3, color=RED, fontweight="bold")
    ax.set_title("(d) 机理模型动力学参数失配（k_max 偏差）对 MPC 的影响", fontsize=9.3, fontweight="bold", color=INK, loc="left", pad=5)
    ax.set_xlabel("MPC 内部模型 k_max 相对真实值偏差 (%)", fontsize=8.4, color=GRAY)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower center", fontsize=7.3, facecolor=WHITE)

    for a in list(axes.flat) + [ax_r]:
        a.tick_params(labelsize=7.9)
    fig.savefig(LAB_FIG / "lab_sim_sensitivity.png", dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved lab_sim_sensitivity.png")


def make_lab_agent():
    """Slide 18 conceptual Trustworthy Decision Agent architecture in clean flat SimHei style (no nested cards)."""
    fig, ax = plt.subplots(figsize=(8.6, 5.15))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 12.2); ax.set_ylim(0, 7.4); ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=1.4, ls="-", z=3):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def arr(x1, y1, x2, y2, col=NAVY, lw=1.8, ls="-", ms=12):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.32}",
                                     color=col, lw=lw, ls=ls, zorder=5))

    ax.text(6.10, 7.12, "概念性架构构想（基于现有 PINN 与 MPC 演进提出，尚未实际工程部署）",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=RED)

    agents = [
        (0.25, 4.95, 2.68, 1.70, TINT_BLUE,  NAVY,  "1. 数据感知智能体", "SCADA / 在线传感采集\n异常检测与缺失补全\n仪表健康诊断"),
        (3.25, 4.95, 2.68, 1.70, TINT_TEAL,  TEAL,  "2. 水质预测智能体", "RTD 时滞对齐分析\nPINN 物理约束预测\n不确定性区间输出"),
        (6.25, 4.95, 2.68, 1.70, TINT_AMBER, AMBER, "3. 调控优化智能体", "滚动 MPC 候选寻优\n水质-药耗-能耗-碳排\n多目标帕累托权衡"),
        (9.25, 4.95, 2.70, 1.70, TINT_BLUE,  NAVY,  "4. 机理知识智能体", "ASM / 化学除磷机理\n排放标准与工艺边界\n因果约束与规则库"),
    ]
    for x0, y0, w, h, fc, ec, tit, desc in agents:
        box(x0, y0, w, h, fc, ec, lw=1.5)
        ax.text(x0 + w / 2, y0 + h - 0.30, tit, ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK)
        ax.plot([x0 + 0.14, x0 + w - 0.14], [y0 + h - 0.54, y0 + h - 0.54], color=ec, lw=0.9, alpha=0.5)
        ax.text(x0 + w / 2, y0 + 0.56, desc, ha="center", va="center", fontsize=8.4, color=INK, linespacing=1.35)

    # Flat clean Shared State Hub bar (NO nested cards inside!)
    box(0.25, 2.95, 11.70, 1.15, SOFT_BG, NAVY, lw=1.8)
    ax.text(6.10, 3.80, "共享状态中心（Shared State Hub）", ha="center", va="center", fontsize=10.6, fontweight="bold", color=NAVY)
    ax.text(6.10, 3.28, "实时状态与预测轨迹   |   多套候选调控方案   |   可溯源机理决策依据   |   历史执行与偏差日志",
            ha="center", va="center", fontsize=8.8, color=INK)

    for x0, _, w, _, _, ec, _, _ in agents:
        cx = x0 + w / 2
        arr(cx - 0.14, 4.93, cx - 0.14, 4.13, col=ec, lw=1.5, ms=10)
        arr(cx + 0.14, 4.13, cx + 0.14, 4.93, col=ec, lw=1.5, ls="--", ms=10)

    box(0.25, 0.35, 3.70, 1.80, TINT_RED, RED, lw=1.6)
    ax.text(2.10, 1.82, "5. 审核模块（Safety Gate）", ha="center", va="center", fontsize=9.8, fontweight="bold", color=RED)
    ax.text(2.10, 0.98, "- 物理与法规安全边界硬校验\n- 证据一致性与置信度核查\n- 高风险工况触发人工确认",
            ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.35)

    box(4.45, 0.35, 3.40, 1.80, TINT_AMBER, AMBER, lw=1.6)
    ax.text(6.15, 1.82, "6. 执行模块", ha="center", va="center", fontsize=9.8, fontweight="bold", color=AMBER)
    ax.text(6.15, 0.98, "- 下发经审核的加药/曝气建议\n- 遵循 PLC 安全联锁与限幅\n- 异常时自动回退至常规 PID",
            ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.35)

    box(8.35, 0.35, 3.60, 1.80, TINT_TEAL, TEAL, lw=1.6)
    ax.text(10.15, 1.82, "污水处理物理系统", ha="center", va="center", fontsize=9.8, fontweight="bold", color=TEAL)
    ax.text(10.15, 0.98, "- 生化池 / 化学除磷反应单元\n- 实际出水质量与药耗反馈\n- 结果回写共享状态中心",
            ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.35)

    arr(2.60, 2.93, 2.10, 2.18, col=RED, lw=1.9, ms=13)
    arr(3.98, 1.25, 4.42, 1.25, col=INK, lw=2.0, ms=13)
    arr(7.88, 1.25, 8.32, 1.25, col=AMBER, lw=2.0, ms=13)
    arr(10.15, 2.18, 9.85, 2.93, col=TEAL, lw=1.9, ls="--", ms=13)
    ax.text(10.65, 2.55, "效果反馈", fontsize=8.6, fontweight="bold", color=TEAL)

    fig.savefig(LAB_FIG / "lab_trustworthy_agent.png", dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved lab_trustworthy_agent.png (SimHei flat)")


def make_pinn_mpc_arch():
    """P08: Unified PINN-MPC Closed-Loop Precision Phosphorus Control Architecture Infographic."""
    fig, ax = plt.subplots(figsize=(12.6, 4.15))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 15.6); ax.set_ylim(0, 5.2); ax.axis("off")

    def node(x, y, w, h, fc, ec, step, title, lines, lw=1.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
                                    fc=fc, ec=ec, lw=lw, zorder=3))
        # Top thin colored header bar
        ax.add_patch(FancyBboxPatch((x, y + h - 0.56), w, 0.56, boxstyle="round,pad=0.04,rounding_size=0.14",
                                    fc=ec, ec="none", zorder=4))
        ax.add_patch(Rectangle((x - 0.04, y + h - 0.58), w + 0.08, 0.20, fc=ec, ec="none", zorder=4))
        ax.text(x + w / 2, y + h - 0.28, f"{step} {title}", ha="center", va="center",
                fontsize=9.6, fontweight="bold", color=WHITE, zorder=5)
        ax.text(x + w / 2, y + (h - 0.58) / 2, lines, ha="center", va="center",
                fontsize=8.3, color="#000000", linespacing=1.42, zorder=5)

    def arr(x1, y1, x2, y2, col=NAVY, lw=2.0, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>,head_length=7,head_width=4.2",
                                     color=col, lw=lw, ls=ls, zorder=6))

    # Top main closed-loop 5 stages (y = 2.40..4.85)
    stages = [
        (0.20, 2.48, 2.55, 2.38, SOFT_BG,    STEEL, "①", "在线感知SCADA",
         "进水流量Q(t)、进水TP\n出水在线TP(滞后τd)\npH/碱度/DO/泵频状态"),
        (3.25, 2.48, 2.65, 2.38, TINT_BLUE,  NAVY,  "②", "RTD时滞对齐",
         "停留时间分布E(τ)建模\n消除进出水时空错位\n严禁随机切分防泄露"),
        (6.40, 2.48, 2.85, 2.38, TINT_TEAL,  TEAL,  "③", "PINN物理预测内核",
         "自动微分求解∂Ĉ/∂t\n物料守恒+除磷动力学残差\n输出未来Np步轨迹Ĉk"),
        (9.75, 2.48, 2.85, 2.38, TINT_AMBER, AMBER, "④", "Smith-MPC滚动优化",
         "Smith观测器抵消纯滞后\n经济贴边寻优+泵硬约束\n仅执行首步u*(k|k)重算"),
        (13.10, 2.48, 2.30, 2.38, TINT_RED,  RED,   "⑤", "执行与安全兜底",
         "变频计量泵精准加药\nPLC限幅+异常退回PID\n化学除磷反应池响应"),
    ]
    for st in stages:
        node(*st)

    # Forward arrows connecting stages 1->2->3->4->5
    arr(2.79, 3.66, 3.21, 3.66, col=STEEL)
    arr(5.94, 3.66, 6.36, 3.66, col=NAVY)
    arr(9.29, 3.66, 9.71, 3.66, col=TEAL)
    arr(12.64, 3.66, 13.06, 3.66, col=AMBER)

    # Two mechanistic foundation bands below stages 2-3 & 4-5 (y = 0.72..1.90)
    ax.add_patch(FancyBboxPatch((3.25, 0.76), 6.00, 1.12, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=WHITE, ec=TEAL, lw=1.4, ls="--", zorder=2))
    ax.text(6.25, 1.60, "环境工程机理支撑A：质量守恒与非理想混合输运", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=TEAL, zorder=5)
    ax.text(6.25, 1.08, "V·∂Ĉ/∂t=Q(Cin-Ĉ)-V·r(Ĉ,u) | Ltotal=Ldata+λ·Lphysics | 梯度平衡防刚性病态",
            ha="center", va="center", fontsize=7.1, color="#000000", zorder=5)

    ax.add_patch(FancyBboxPatch((9.75, 0.76), 5.65, 1.12, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=WHITE, ec=AMBER, lw=1.4, ls="--", zorder=2))
    ax.text(12.57, 1.60, "环境工程机理支撑B：化学除磷竞争反应与执行器边界", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=AMBER, zorder=5)
    ax.text(12.57, 1.08, "AlPO4沉淀vs.Al(OH)3吸附 | pH/碱度窗口 | u∈[0,18]mgAl/L, |Δu|≤3.5",
            ha="center", va="center", fontsize=7.1, color="#000000", zorder=5)

    # Upward mechanistic injection arrows
    arr(4.58, 1.92, 4.58, 2.44, col=TEAL, lw=1.6, ls="--")
    arr(7.82, 1.92, 7.82, 2.44, col=TEAL, lw=1.6, ls="--")
    arr(11.18, 1.92, 11.18, 2.44, col=AMBER, lw=1.6, ls="--")
    arr(14.25, 1.92, 14.25, 2.44, col=AMBER, lw=1.6, ls="--")

    # Closed-loop feedback path along the very bottom (y = 0.22) from Stage 5 back to Stage 1 & Stage 4
    ax.plot([14.25, 14.25, 1.48, 1.48], [0.72, 0.24, 0.24, 2.42], color=NAVY, lw=1.8, ls="-", zorder=4)
    arr(1.48, 2.00, 1.48, 2.44, col=NAVY, lw=1.8)
    ax.plot([11.18, 11.18], [0.24, 0.72], color=NAVY, lw=1.5, ls=":", zorder=4)
    ax.text(7.85, 0.24, "  实测出水TP与投药状态闭环反馈（在线更新Smith偏差观测器与PINN残差校准）  ",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.18", fc=TINT_BLUE, ec=NAVY, lw=0.8), zorder=6)

    fig.savefig(LAB_FIG / "fig_pinn_mpc_arch.png", dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved fig_pinn_mpc_arch.png")


def make_lag_phase_mechanism():
    """P05: Compact control-theoretic visual comparing PI lag/overshoot vs. Smith-MPC anticipatory damping."""
    fig, ax = plt.subplots(figsize=(5.6, 2.05))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(SOFT_BG)
    t = np.linspace(0, 10, 300)
    shock = 0.25 + 0.55 * np.exp(-0.5 * ((t - 3.2) / 0.85) ** 2)
    pi_dose = 0.22 + 0.62 * np.exp(-0.5 * ((t - 4.7) / 0.90) ** 2) + 0.14 * np.exp(-0.5 * ((t - 6.6) / 0.75) ** 2)
    mpc_dose = 0.22 + 0.46 * np.exp(-0.5 * ((t - 3.0) / 1.05) ** 2)

    ax.fill_between(t, 0, shock, color=STEEL, alpha=0.14, label="进水磷冲击负荷")
    ax.plot(t, shock, color=STEEL, lw=1.4, ls=":")
    ax.plot(t, pi_dose, color=RED, lw=2.0, ls="--", label="反馈PI：滞后τd→过冲振荡")
    ax.plot(t, mpc_dose, color=TEAL, lw=2.2, label="前瞻MPC：提前提泵平稳削峰")

    # Mark phase lag arrow
    ax.annotate("", xy=(4.7, 0.86), xytext=(3.2, 0.86), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.3))
    ax.text(3.95, 0.90, "纯滞后τd(相位滞后-ωτd)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=RED)
    ax.annotate("冲击退去期过量投药", xy=(6.5, 0.36), xytext=(7.2, 0.60),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.1),
                fontsize=7.3, fontweight="bold", color=RED, ha="center")

    ax.set_xlim(0.5, 9.5); ax.set_ylim(0, 1.08)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("时间进程 →", fontsize=8.0, color=GRAY)
    ax.set_ylabel("归一化负荷/药量", fontsize=8.0, color=GRAY)
    ax.set_title("物理机理对比：纯滞后诱发PI过冲 vs. 前瞻预测平滑削峰", fontsize=8.6, fontweight="bold", color=INK, loc="left", pad=4)
    ax.legend(loc="upper right", fontsize=7.0, facecolor=WHITE, edgecolor=BORDER, framealpha=0.95)
    fig.savefig(LAB_FIG / "fig_lag_phase_mechanism.png", dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_lag_phase_mechanism.png")


def make_chemp_pathway():
    """P12: Dual-pathway competitive chemical phosphorus removal & alkalinity/nitrification coupling schematic."""
    fig, ax = plt.subplots(figsize=(6.4, 2.38))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 10.95); ax.set_ylim(0, 3.9); ax.axis("off")

    def pill(x, y, w, h, fc, ec, title, body, title_col=None, lw=1.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=lw, zorder=3))
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=title_col or ec, zorder=5)
        ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center",
                fontsize=7.3, color="#000000", linespacing=1.34, zorder=5)

    def arr(x1, y1, x2, y2, col=NAVY, lw=1.6):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.6",
                                     color=col, lw=lw, zorder=5))

    # Left input pill
    pill(0.12, 1.32, 1.80, 1.30, TINT_BLUE, NAVY, "铝/铁盐投加", r"$\mathrm{Al}^{3+}/\mathrm{Fe}^{3+}$" + "\n(PAC/PFS)")

    # Path A (top middle)
    pill(2.48, 2.38, 4.02, 1.36, TINT_TEAL, TEAL, "路径A：瞬时化学共沉淀",
         r"$\mathrm{Me}^{3+}+\mathrm{PO}_4^{3-}\rightarrow\mathrm{MePO}_4\downarrow$" + "\n理论Me:P=1:1(高磷区主导)")

    # Path B (bottom middle)
    pill(2.48, 0.22, 4.02, 1.52, TINT_AMBER, AMBER, "路径B：竞争水解与表面络合",
         r"$\mathrm{Me}^{3+}+3\mathrm{OH}^-\rightarrow\mathrm{Me(OH)}_3\mathrm{(am)}$絮体" + "\n吸附网捕残磷(TP<0.5mg/L主导)\n致Me/ΔP非线性跃升至2.5-4.0")

    # Right outputs: solid separation (top) & alkalinity/nitrification coupling (bottom)
    pill(7.15, 2.38, 3.65, 1.36, SOFT_BG, NAVY, "沉淀/过滤固液分离",
         "无机化学磷占实厂总磷38-70%\n上海8厂污泥磷占比达84.3%")
    pill(7.15, 0.22, 3.65, 1.52, TINT_RED, RED, "跨工艺副效应与边界约束",
         r"耗碱约5.5mg$\mathrm{CaCO}_3$/mgAl" + "\npH偏移(最佳5.5-7.0)→抑制硝化\n过量加药→化学污泥激增")

    arr(1.96, 2.22, 2.43, 2.95, col=TEAL)
    arr(1.96, 1.72, 2.43, 1.00, col=AMBER)
    arr(6.55, 3.05, 7.10, 3.05, col=NAVY)
    arr(6.55, 1.15, 7.10, 2.75, col=TEAL)
    arr(6.55, 0.92, 7.10, 0.92, col=RED)

    fig.savefig(LAB_FIG / "fig_chemp_pathway.png", dpi=300, facecolor=WHITE, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_chemp_pathway.png")


if __name__ == "__main__":
    soften_cover_bg()
    crop_journal_panels()
    make_lab_rtd_curve()
    make_lab_mep_curve()
    make_lab_mpc_receding()
    make_lab_sim_baseline()
    make_lab_sim_sensitivity()
    make_lab_agent()
    make_pinn_mpc_arch()
    make_lag_phase_mechanism()
    make_chemp_pathway()
    print("ALL YAHEI CHARTS & TECHNICAL INFOGRAPHICS READY!")
