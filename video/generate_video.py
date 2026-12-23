"""
Generate Real-Data-Driven Dynamic Control Simulation Video (52 seconds, 1280x720, 24 fps, H.264 MP4).

Side-by-side comparison of TWO identical continuous-flow chemical phosphorus removal reactors
under the EXACT SAME 48-hour dynamic influent shocks (driven 100% by simulation/results/baseline_simulation.csv):
    - LEFT  Reactor: Strategy B — Traditional Feedback PI Control (delayed reactive dosing)
    - RIGHT Reactor: Strategy C — Model Predictive Control (MPC, anticipatory precision dosing)

Exports:
    - video/control_simulation.mp4  (playable H.264 yuv420p MP4 for PowerPoint & standalone playback)
    - video/video_poster.png        (high-res poster frame at peak shock contrast for PPT thumbnail/PDF)
"""

import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon

# Morandi Academic Palette
BG_IVORY   = "#F5F5F0"
CARD_WHITE = "#FFFFFF"
CARD_LINEN = "#EFEFE8"
INK_DARK   = "#293F3A"
INK_GRAY   = "#4A5250"
INK_MUTED  = "#6E7775"
BORDER_CLR = "#D4DAD5"

WATER_GRN  = "#7C9B8E"
WATER_DARK = "#3F6354"
WATER_TINT = "#E6EFEA"
AI_BLUE    = "#809BAE"
AI_DARK    = "#44667C"
AI_TINT    = "#E6EEF3"
OPT_BROWN  = "#BD9C7D"
OPT_DARK   = "#8E6A47"
ALERT_RED  = "#B85D53"
ALERT_TINT = "#F7E9E7"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Segoe UI", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

ROOT = Path(__file__).resolve().parent.parent
SIM_CSV = ROOT / "simulation" / "results" / "baseline_simulation.csv"
SIM_JSON = ROOT / "simulation" / "results" / "baseline_summary.json"
OUT_MP4 = ROOT / "video" / "control_simulation.mp4"
OUT_POSTER = ROOT / "video" / "video_poster.png"
FFMPEG_BIN = shutil.which("ffmpeg") or "ffmpeg"


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def blend_color(c1, c2, alpha: float):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    r1, g1, b1 = hex_to_rgb(c1)
    r2, g2, b2 = hex_to_rgb(c2)
    return (r1 * (1 - alpha) + r2 * alpha, g1 * (1 - alpha) + g2 * alpha, b1 * (1 - alpha) + b2 * alpha)


def build_video():
    df = pd.read_csv(SIM_CSV)
    with open(SIM_JSON, encoding="utf-8") as f:
        summ = json.load(f)

    t_sim = df["time_h"].values
    Q_sim = df["Q_m3_h"].values
    Cin_sim = df["C_in_mg_L"].values
    Cpi_sim = df["C_eff_Feedback_PI"].values
    Cmpc_sim = df["C_eff_MPC"].values
    upi_sim = df["u_Feedback_PI"].values
    umpc_sim = df["u_MPC"].values
    chpi_sim = df["cum_chem_Feedback_PI"].values
    chmpc_sim = df["cum_chem_MPC"].values

    # Cumulative exceedance hours over time
    dt_sim = t_sim[1] - t_sim[0]
    exc_pi_cum = np.cumsum((Cpi_sim > 0.50).astype(float)) * dt_sim
    exc_mpc_cum = np.cumsum((Cmpc_sim > 0.50).astype(float)) * dt_sim

    # Video timing: 24 fps, 52 seconds total = 1248 frames
    #   0..1.5 s (36 frames): intro pause at t=0
    #   1.5..48.5 s (1128 frames): smooth 48-hour simulation playback (~1.02 h per second)
    #   48.5..52.0 s (84 frames): final summary hold at t=48 h
    fps = 24
    n_intro = 36
    n_run = 1128
    n_outro = 84
    n_total = n_intro + n_run + n_outro

    # Map each frame to simulation index (interpolated smoothly onto frame times)
    frame_times = np.concatenate([
        np.zeros(n_intro),
        np.linspace(0.0, 48.0, n_run),
        np.full(n_outro, 48.0),
    ])

    Q_f = np.interp(frame_times, t_sim, Q_sim)
    Cin_f = np.interp(frame_times, t_sim, Cin_sim)
    Cpi_f = np.interp(frame_times, t_sim, Cpi_sim)
    Cmpc_f = np.interp(frame_times, t_sim, Cmpc_sim)
    upi_f = np.interp(frame_times, t_sim, upi_sim)
    umpc_f = np.interp(frame_times, t_sim, umpc_sim)
    chpi_f = np.interp(frame_times, t_sim, chpi_sim)
    chmpc_f = np.interp(frame_times, t_sim, chmpc_sim)
    expi_f = np.interp(frame_times, t_sim, exc_pi_cum)
    exmpc_f = np.interp(frame_times, t_sim, exc_mpc_cum)

    # Fixed 1280x720 figure (12.8 x 7.2 in at 100 dpi)
    W_PX, H_PX = 1280, 720
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.patch.set_facecolor(BG_IVORY)

    # Layout axes manually for surgical precision (no tight_layout jitter!)
    # Header strip: y in [0.90, 0.99]
    ax_hdr = fig.add_axes([0.02, 0.905, 0.96, 0.085])
    ax_hdr.set_facecolor(BG_IVORY)
    ax_hdr.set_xlim(0, 100)
    ax_hdr.set_ylim(0, 10)
    ax_hdr.axis("off")

    ax_hdr.text(0.5, 5.0, "动态进水冲击下污水处理化学除磷控制仿真对比",
                fontsize=16.5, fontweight="bold", color=INK_DARK, va="center")
    # Time & influent banner pill on right of header
    hdr_pill = FancyBboxPatch((69.0, 1.0), 30.5, 8.2, boxstyle="round,pad=0.2,rounding_size=0.8",
                              fc=CARD_WHITE, ec=WATER_DARK, lw=1.4)
    ax_hdr.add_patch(hdr_pill)
    txt_time = ax_hdr.text(84.2, 6.6, "t = 00.0 h / 48.0 h", ha="center", va="center",
                           fontsize=11.8, fontweight="bold", color=INK_DARK)
    txt_inf = ax_hdr.text(84.2, 2.8, "进水 Q = 1000 m³/h | C_in = 2.40 mg/L", ha="center", va="center",
                          fontsize=8.8, fontweight="bold", color=WATER_DARK)

    # Top row: Two visual reactor animations (Left: Feedback PI; Right: MPC)
    ax_left = fig.add_axes([0.025, 0.515, 0.46, 0.375])
    ax_right = fig.add_axes([0.515, 0.515, 0.46, 0.375])

    def setup_reactor_ax(ax, title, accent, accent_tint):
        ax.set_facecolor(CARD_WHITE)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5.2)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(1.8)
        # Title bar
        ax.add_patch(Rectangle((0, 4.48), 10, 0.72, fc=accent_tint, ec="none", zorder=1))
        ax.text(0.28, 4.84, title, fontsize=11.0, fontweight="bold", color=INK_DARK, va="center", zorder=3)
        status_badge = FancyBboxPatch((7.65, 4.60), 2.12, 0.48, boxstyle="round,pad=0.04,rounding_size=0.10",
                                      fc=WATER_DARK, ec="none", zorder=3)
        ax.add_patch(status_badge)
        txt_status = ax.text(8.71, 4.84, "出水达标", ha="center", va="center",
                             fontsize=9.0, fontweight="bold", color="#FFFFFF", zorder=4)

        # Reactor vessel walls (x in [1.8, 5.8], y in [0.55, 3.35])
        ax.add_patch(Rectangle((1.8, 0.55), 4.0, 2.80, fc=BG_IVORY, ec=INK_DARK, lw=2.0, zorder=2))
        liquid_rect = Rectangle((1.84, 0.58), 3.92, 2.25, fc=WATER_TINT, ec="none", zorder=2)
        ax.add_patch(liquid_rect)
        # Surface wave line
        wx = np.linspace(1.84, 5.76, 40)
        wave_line, = ax.plot(wx, np.full_like(wx, 2.83), color=accent, lw=1.8, zorder=4)
        # Impeller shaft & blade
        ax.plot([3.80, 3.80], [1.25, 3.65], color=INK_DARK, lw=2.2, zorder=5)
        blade_line, = ax.plot([3.15, 4.45], [1.25, 1.25], color=INK_DARK, lw=3.8, zorder=5)

        # Influent pipe (left) & Effluent pipe (right)
        ax.add_patch(Rectangle((0.25, 2.38), 1.55, 0.28, fc=WATER_GRN, ec=INK_DARK, lw=1.1, zorder=3))
        ax.text(0.95, 2.90, "进水冲击", ha="center", va="center", fontsize=8.3, fontweight="bold", color=WATER_DARK)
        in_glow = Rectangle((0.27, 2.40), 1.51, 0.24, fc=WATER_GRN, ec="none", alpha=0.8, zorder=3)
        ax.add_patch(in_glow)

        ax.add_patch(Rectangle((5.80, 2.38), 1.30, 0.28, fc=WATER_TINT, ec=INK_DARK, lw=1.1, zorder=3))
        eff_pipe = Rectangle((5.82, 2.40), 1.26, 0.24, fc=WATER_GRN, ec="none", alpha=0.85, zorder=3)
        ax.add_patch(eff_pipe)
        ax.text(6.48, 2.90, "出水 TP", ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK_DARK)

        # Dosing hopper & animated coagulant stream (top-left of tank)
        ax.add_patch(FancyBboxPatch((2.15, 3.65), 1.25, 0.56, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    fc=OPT_BROWN, ec=INK_DARK, lw=1.2, zorder=4))
        ax.text(2.77, 3.93, "PAC 加药泵", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=5)
        dose_stream = Rectangle((2.70, 2.83), 0.14, 0.82, fc=OPT_DARK, ec="none", alpha=0.7, zorder=4)
        ax.add_patch(dose_stream)

        # Animated floc particles inside reactor (fixed random seeds, gentle swirl)
        rng = np.random.default_rng(7)
        fx0 = rng.uniform(2.05, 5.55, 28)
        fy0 = rng.uniform(0.75, 2.65, 28)
        floc_scat = ax.scatter(fx0, fy0, s=16, c=OPT_DARK, alpha=0.45, zorder=4)

        # Right KPI panel inside reactor card (x in [7.2, 9.8])
        kpi_box = FancyBboxPatch((7.22, 0.52), 2.55, 3.68, boxstyle="round,pad=0.06,rounding_size=0.10",
                                 fc=BG_IVORY, ec=BORDER_CLR, lw=1.1, zorder=2)
        ax.add_patch(kpi_box)
        ax.text(8.50, 3.92, "实时出水 TP", ha="center", va="center", fontsize=8.3, color=INK_MUTED, zorder=3)
        txt_c = ax.text(8.50, 3.45, "0.360 mg/L", ha="center", va="center", fontsize=12.0, fontweight="bold", color=INK_DARK, zorder=3)
        ax.text(8.50, 2.95, "当前投药量 u(t)", ha="center", va="center", fontsize=8.3, color=INK_MUTED, zorder=3)
        txt_u = ax.text(8.50, 2.50, "3.20 mg/L", ha="center", va="center", fontsize=11.0, fontweight="bold", color=accent, zorder=3)
        ax.text(8.50, 1.98, "累计药耗 (kg Al)", ha="center", va="center", fontsize=8.3, color=INK_MUTED, zorder=3)
        txt_ch = ax.text(8.50, 1.54, "0.0 kg", ha="center", va="center", fontsize=11.0, fontweight="bold", color=OPT_DARK, zorder=3)
        ax.text(8.50, 1.04, "累计超标时长", ha="center", va="center", fontsize=8.3, color=INK_MUTED, zorder=3)
        txt_ex = ax.text(8.50, 0.70, "0.00 h", ha="center", va="center", fontsize=10.5, fontweight="bold", color=WATER_DARK, zorder=3)

        ax.text(3.80, 0.25, "反应沉淀区（名义 HRT = 2.0 h）", ha="center", va="center", fontsize=8.0, color=INK_MUTED)

        return {
            "badge": status_badge, "txt_status": txt_status,
            "liquid": liquid_rect, "wave": wave_line, "wx": wx,
            "blade": blade_line, "in_glow": in_glow, "eff_pipe": eff_pipe,
            "dose_stream": dose_stream, "floc": floc_scat, "fx0": fx0, "fy0": fy0,
            "txt_c": txt_c, "txt_u": txt_u, "txt_ch": txt_ch, "txt_ex": txt_ex,
        }

    ui_left = setup_reactor_ax(ax_left, "左侧：传统反馈 PI 控制", AI_DARK, AI_TINT)
    ui_right = setup_reactor_ax(ax_right, "右侧：预测优化控制 MPC", WATER_DARK, WATER_TINT)

    # Bottom row: 3 synchronized live charts
    ax_tp = fig.add_axes([0.055, 0.070, 0.345, 0.382])
    ax_u  = fig.add_axes([0.455, 0.070, 0.265, 0.382])
    ax_ch = fig.add_axes([0.775, 0.070, 0.205, 0.382])

    # Style Chart 1: Effluent TP
    ax_tp.set_facecolor(CARD_WHITE)
    ax_tp.set_xlim(0, 48)
    ax_tp.set_ylim(0.08, 0.76)
    ax_tp.axhline(0.50, color=ALERT_RED, ls="--", lw=1.4, label="一级A限值 0.50")
    # Faint background influent shock guide on twin axis
    ax_tp_in = ax_tp.twinx()
    ax_tp_in.fill_between(t_sim, 0, Cin_sim, color=WATER_GRN, alpha=0.11)
    ax_tp_in.set_ylim(0, 7.5)
    ax_tp_in.set_yticks([])
    ax_tp_in.spines["top"].set_visible(False)
    ax_tp_in.spines["right"].set_visible(False)

    ln_tp_pi, = ax_tp.plot([], [], color=AI_DARK, lw=2.1, label="反馈 PI 出水")
    ln_tp_mpc, = ax_tp.plot([], [], color=WATER_DARK, lw=2.4, label="MPC 出水")
    pt_tp_pi, = ax_tp.plot([], [], "o", color=AI_DARK, ms=6.5, zorder=6)
    pt_tp_mpc, = ax_tp.plot([], [], "o", color=WATER_DARK, ms=6.5, zorder=6)
    cur_tp = ax_tp.axvline(0, color=INK_MUTED, ls=":", lw=1.1)
    ax_tp.set_title("实时出水总磷 TP", fontsize=9.5, fontweight="bold", color=INK_DARK, loc="left", pad=5)
    ax_tp.set_xlabel("运行时间 (h)", fontsize=8.5, color=INK_GRAY)
    ax_tp.set_ylabel("出水 TP (mg/L)", fontsize=8.5, color=INK_DARK)
    ax_tp.grid(True, ls=":", alpha=0.45)
    ax_tp.legend(loc="upper left", fontsize=7.6, facecolor=CARD_WHITE, framealpha=0.92)
    ax_tp.tick_params(labelsize=8.0)

    # Style Chart 2: Coagulant Dosing u(t)
    ax_u.set_facecolor(CARD_WHITE)
    ax_u.set_xlim(0, 48)
    ax_u.set_ylim(0, 19.5)
    ax_u.axhline(18.0, color=ALERT_RED, ls=":", lw=1.1)
    ln_u_pi, = ax_u.plot([], [], color=AI_DARK, lw=1.9, label="反馈 PI 投药")
    ln_u_mpc, = ax_u.plot([], [], color=WATER_DARK, lw=2.3, label="MPC 投药")
    pt_u_pi, = ax_u.plot([], [], "o", color=AI_DARK, ms=6.0, zorder=6)
    pt_u_mpc, = ax_u.plot([], [], "o", color=WATER_DARK, ms=6.0, zorder=6)
    cur_u = ax_u.axvline(0, color=INK_MUTED, ls=":", lw=1.1)
    ax_u.set_title("实时药剂投加量 u(t)", fontsize=9.5, fontweight="bold", color=INK_DARK, loc="left", pad=5)
    ax_u.set_xlabel("运行时间 (h)", fontsize=8.5, color=INK_GRAY)
    ax_u.set_ylabel("投药量 (mg Al/L)", fontsize=8.5, color=INK_DARK)
    ax_u.grid(True, ls=":", alpha=0.45)
    ax_u.legend(loc="upper left", fontsize=7.6, facecolor=CARD_WHITE, framealpha=0.92)
    ax_u.tick_params(labelsize=8.0)

    # Style Chart 3: Cumulative Chemical Consumption (Live bars + saving callout)
    ax_ch.set_facecolor(CARD_WHITE)
    ax_ch.set_xlim(-0.55, 1.55)
    ax_ch.set_ylim(0, 395)
    ax_ch.set_xticks([0, 1])
    ax_ch.set_xticklabels(["反馈 PI", "预测 MPC"], fontsize=8.8, fontweight="bold", color=INK_DARK)
    bars_ch = ax_ch.bar([0, 1], [0.0, 0.0], width=0.52, color=[AI_DARK, WATER_DARK], edgecolor=INK_DARK, lw=0.9)
    txt_bar_pi = ax_ch.text(0, 8, "0 kg", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=AI_DARK)
    txt_bar_mpc = ax_ch.text(1, 8, "0 kg", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=WATER_DARK)
    txt_saving = ax_ch.text(0.5, 360, "实时节药率: 0.0%", ha="center", va="center",
                            fontsize=8.8, fontweight="bold", color=WATER_DARK,
                            bbox=dict(boxstyle="round,pad=0.28", fc=WATER_TINT, ec=WATER_DARK, lw=1.0))
    ax_ch.set_title("累计药剂消耗量", fontsize=9.5, fontweight="bold", color=INK_DARK, loc="left", pad=5)
    ax_ch.set_ylabel("累计铝盐 (kg Al)", fontsize=8.5, color=INK_DARK)
    ax_ch.grid(True, axis="y", ls=":", alpha=0.45)
    ax_ch.tick_params(axis="y", labelsize=8.0)

    # Pipe raw RGBA frames directly to FFmpeg H.264 (yuv420p, high compatibility with PowerPoint & Windows Media Player!)
    cmd = [
        FFMPEG_BIN, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W_PX}x{H_PX}",
        "-pix_fmt", "rgba",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "medium",
        "-crf", "20",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Poster frame index: right at Peak Shock #2 contrast (t ≈ 34.9 h)
    poster_idx = int(np.argmin(np.abs(frame_times - 34.9)))

    def update_reactor(ui, c_val, u_val, ch_val, ex_val, cin_val, frame_i):
        # Color interpolation based on TP compliance (clean teal-green -> warm amber -> muted red above 0.50)
        if c_val <= 0.45:
            liq_col = blend_color(WATER_TINT, "#D6E6DF", c_val / 0.45)
            pipe_col = WATER_GRN
        elif c_val <= 0.50:
            liq_col = blend_color("#D6E6DF", "#EFE0CF", (c_val - 0.45) / 0.05)
            pipe_col = OPT_BROWN
        else:
            liq_col = blend_color("#EFE0CF", "#E6B8B2", min(1.0, (c_val - 0.50) / 0.18))
            pipe_col = ALERT_RED
        ui["liquid"].set_facecolor(liq_col)
        ui["eff_pipe"].set_facecolor(pipe_col)

        # Influent pipe tint intensifies with influent TP shock
        in_alpha = np.clip((cin_val - 2.0) / 3.2, 0.0, 1.0)
        ui["in_glow"].set_facecolor(blend_color(WATER_GRN, ALERT_RED, in_alpha * 0.78))

        # Status badge
        if c_val > 0.50:
            ui["badge"].set_facecolor(ALERT_RED)
            ui["txt_status"].set_text("超标预警!")
            ui["txt_c"].set_color(ALERT_RED)
        else:
            ui["badge"].set_facecolor(WATER_DARK)
            ui["txt_status"].set_text("出水达标")
            ui["txt_c"].set_color(INK_DARK)

        # Animated surface wave & rotating impeller
        phase = frame_i * 0.28
        ui["wave"].set_ydata(2.83 + 0.045 * np.sin(3.4 * ui["wx"] + phase))
        half_blade = 0.65 * abs(np.cos(frame_i * 0.22)) + 0.12
        ui["blade"].set_xdata([3.80 - half_blade, 3.80 + half_blade])

        # Dosing stream thickness proportional to u(t)
        w_stream = 0.05 + 0.24 * np.clip(u_val / 18.0, 0.0, 1.0)
        ui["dose_stream"].set_x(2.77 - w_stream / 2.0)
        ui["dose_stream"].set_width(w_stream)
        ui["dose_stream"].set_alpha(0.35 + 0.60 * np.clip(u_val / 18.0, 0.0, 1.0))

        # Swirl flocs & scale size mildly with coagulant dose
        fx = ui["fx0"] + 0.14 * np.sin(phase * 0.45 + ui["fy0"] * 3.0)
        fy = ui["fy0"] + 0.08 * np.cos(phase * 0.45 + ui["fx0"] * 2.5)
        ui["floc"].set_offsets(np.column_stack([fx, fy]))
        ui["floc"].set_sizes(np.full(len(fx), 10.0 + 18.0 * np.clip(u_val / 15.0, 0.0, 1.0)))

        # Live KPI numbers
        ui["txt_c"].set_text(f"{c_val:.3f} mg/L")
        ui["txt_u"].set_text(f"{u_val:.2f} mg/L")
        ui["txt_ch"].set_text(f"{ch_val:.1f} kg")
        ui["txt_ex"].set_text(f"{ex_val:.2f} h")
        ui["txt_ex"].set_color(ALERT_RED if ex_val > 0.05 else WATER_DARK)

    print(f"Rendering {n_total} frames ({n_total/fps:.1f} s at {fps} fps) to {OUT_MP4} ...")
    for fi in range(n_total):
        t_cur = frame_times[fi]
        txt_time.set_text(f"t = {t_cur:04.1f} h / 48.0 h")
        shock_tag = "  [冲击峰值!]" if Cin_f[fi] > 3.6 else ""
        txt_inf.set_text(f"进水 Q = {Q_f[fi]:4.0f} m³/h | C_in = {Cin_f[fi]:.2f} mg/L{shock_tag}")
        txt_inf.set_color(ALERT_RED if Cin_f[fi] > 3.6 else WATER_DARK)

        update_reactor(ui_left, Cpi_f[fi], upi_f[fi], chpi_f[fi], expi_f[fi], Cin_f[fi], fi)
        update_reactor(ui_right, Cmpc_f[fi], umpc_f[fi], chmpc_f[fi], exmpc_f[fi], Cin_f[fi], fi)

        # Update live curves up to t_cur
        mask = t_sim <= t_cur + 1e-9
        ts = t_sim[mask]
        ln_tp_pi.set_data(ts, Cpi_sim[mask])
        ln_tp_mpc.set_data(ts, Cmpc_sim[mask])
        pt_tp_pi.set_data([t_cur], [Cpi_f[fi]])
        pt_tp_mpc.set_data([t_cur], [Cmpc_f[fi]])
        cur_tp.set_xdata([t_cur, t_cur])

        ln_u_pi.set_data(ts, upi_sim[mask])
        ln_u_mpc.set_data(ts, umpc_sim[mask])
        pt_u_pi.set_data([t_cur], [upi_f[fi]])
        pt_u_mpc.set_data([t_cur], [umpc_f[fi]])
        cur_u.set_xdata([t_cur, t_cur])

        bars_ch[0].set_height(chpi_f[fi])
        bars_ch[1].set_height(chmpc_f[fi])
        txt_bar_pi.set_position((0, chpi_f[fi] + 8))
        txt_bar_pi.set_text(f"{chpi_f[fi]:.1f} kg")
        txt_bar_mpc.set_position((1, chmpc_f[fi] + 8))
        txt_bar_mpc.set_text(f"{chmpc_f[fi]:.1f} kg")
        if chpi_f[fi] > 1.0:
            sav = 100.0 * (chpi_f[fi] - chmpc_f[fi]) / chpi_f[fi]
            txt_saving.set_text(f"MPC 较 PI 节药: {sav:+.1f}%")
        else:
            txt_saving.set_text("MPC 较 PI 节药: --")

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        proc.stdin.write(buf.tobytes())

        if fi == poster_idx:
            fig.savefig(OUT_POSTER, dpi=150, facecolor=BG_IVORY)
            print(f"Saved video poster frame at t={t_cur:.1f} h -> {OUT_POSTER}")

        if (fi + 1) % 240 == 0:
            print(f"  Progress: {fi+1}/{n_total} frames ({100*(fi+1)/n_total:.0f}%)")

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed (code {ret}):\n{stderr_out}")
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"VIDEO GENERATED SUCCESSFULLY: {OUT_MP4} ({size_mb:.2f} MB, {n_total/fps:.1f} s)")


if __name__ == "__main__":
    build_video()
