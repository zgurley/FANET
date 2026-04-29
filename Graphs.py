
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

<<<<<<< HEAD
CSV_PATH = "Logs/metrics_V1.csv"
OUTPUT_DIR = Path("Plots/V1")
=======
CSV_PATH = "Logs/metrics_V10.csv"
OUTPUT_DIR = Path("Plots/10")
>>>>>>> 36a429312447f10b0765e64750eed3eea45fc751
OUTPUT_DIR.mkdir(exist_ok=True)

STYLE_BG      = "#0d1117"
STYLE_FG      = "#e6edf3"
STYLE_GRID    = "#21262d"
STYLE_PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff", "#ffa657", "#79c0ff"]

plt.rcParams.update({
    "figure.facecolor":  STYLE_BG,
    "axes.facecolor":    STYLE_BG,
    "axes.edgecolor":    STYLE_GRID,
    "axes.labelcolor":   STYLE_FG,
    "axes.titlecolor":   STYLE_FG,
    "xtick.color":       STYLE_FG,
    "ytick.color":       STYLE_FG,
    "text.color":        STYLE_FG,
    "grid.color":        STYLE_GRID,
    "grid.linestyle":    "--",
    "grid.alpha":        0.6,
    "legend.facecolor":  "#161b22",
    "legend.edgecolor":  STYLE_GRID,
    "font.family":       "monospace",
})

df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()
ep = df["episode"]

def save(fig, name):
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=STYLE_BG)
    print(f"  Saved → {path}")
    plt.close(fig)


# Figure 1: Reward overview (episode reward + rolling avg) + epsilon decay
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                          gridspec_kw={"height_ratios": [3, 1]})
fig.suptitle("Reward Overview", fontsize=16, fontweight="bold", y=1.01)

ax1 = axes[0]
ax1.plot(ep, df["avg_reward_100"], color=STYLE_PALETTE[1], linewidth=2.2,
         label="Avg Reward (100 ep)")
ax1.axhline(0, color=STYLE_FG, linewidth=0.5, linestyle=":")
ax1.set_ylabel("Reward")
ax1.legend(loc="upper right")
ax1.grid(True)
ax1.set_title("Episode & Rolling-Average Reward", pad=8)

ax2 = axes[1]
ax2.plot(ep, df["epsilon"], color=STYLE_PALETTE[3], linewidth=1.8, label="Epsilon")
ax2.set_ylabel("Epsilon")
ax2.set_xlabel("Episode")
ax2.legend(loc="upper right")
ax2.grid(True)

plt.tight_layout()
save(fig, "01_reward_overview")

# Plot 2: Packet Success Rate (PSR) per episode + rolling average
fig, ax = plt.subplots(figsize=(14, 5))
fig.suptitle("Packet Success Rate (PSR)", fontsize=16, fontweight="bold")

psr_roll = df["psr"].rolling(50, min_periods=1).mean()
ax.fill_between(ep, df["psr"], alpha=0.15, color=STYLE_PALETTE[2])
ax.plot(ep, df["psr"], color=STYLE_PALETTE[2], alpha=0.4, linewidth=0.9,
        label="Raw PSR")
ax.plot(ep, psr_roll, color=STYLE_PALETTE[2], linewidth=2.2,
        label="PSR (50-ep rolling mean)")
ax.set_xlabel("Episode")
ax.set_ylabel("PSR")
ax.set_ylim(-0.05, 1.1)
ax.legend()
ax.grid(True)

plt.tight_layout()
save(fig, "02_psr")

# Plot 3: Total Packets Delivered vs Dropped per episode (stacked area)
fig, ax = plt.subplots(figsize=(14, 5))
fig.suptitle("Packets Delivered vs Dropped", fontsize=16, fontweight="bold")

ax.stackplot(ep,
             df["total_delivered"], df["total_dropped"],
             labels=["Delivered", "Dropped"],
             colors=[STYLE_PALETTE[1], STYLE_PALETTE[2]],
             alpha=0.75)
ax.set_xlabel("Episode")
ax.set_ylabel("Packet Count")
ax.legend(loc="upper right")
ax.grid(True)

plt.tight_layout()
save(fig, "03_delivered_vs_dropped")

# Plot 4: Delivery Ratio (delivered / sent) per episode + rolling average
fig, ax = plt.subplots(figsize=(14, 5))
fig.suptitle("Delivery Ratio (delivered / sent)", fontsize=16, fontweight="bold")

ratio = df["total_delivered"] / df["total_sent"].replace(0, np.nan)
roll  = ratio.rolling(50, min_periods=1).mean()

ax.fill_between(ep, ratio, alpha=0.15, color=STYLE_PALETTE[0])
ax.plot(ep, ratio, color=STYLE_PALETTE[0], alpha=0.35, linewidth=0.8,
        label="Per-episode ratio")
ax.plot(ep, roll,  color=STYLE_PALETTE[0], linewidth=2.2,
        label="50-ep rolling mean")
ax.set_xlabel("Episode")
ax.set_ylabel("Delivery Ratio")
ax.set_ylim(-0.05, 1.1)
ax.legend()
ax.grid(True)

plt.tight_layout()
save(fig, "04_delivery_ratio")

# Plot 5: Link Dynamics (link breaks and formations per episode)
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle("Link Dynamics", fontsize=16, fontweight="bold")

lb_roll = df["link_breaks"].rolling(30, min_periods=1).mean()
lf_roll = df["link_formations"].rolling(30, min_periods=1).mean()

axes[0].bar(ep, df["link_breaks"], color=STYLE_PALETTE[2], alpha=0.35,
            width=1.0, label="Raw")
axes[0].plot(ep, lb_roll, color=STYLE_PALETTE[2], linewidth=2.0,
             label="30-ep MA")
axes[0].set_ylabel("Link Breaks")
axes[0].legend()
axes[0].grid(True)
axes[0].set_title("Link Breaks per Episode", pad=6)

axes[1].bar(ep, df["link_formations"], color=STYLE_PALETTE[1], alpha=0.35,
            width=1.0, label="Raw")
axes[1].plot(ep, lf_roll, color=STYLE_PALETTE[1], linewidth=2.0,
             label="30-ep MA")
axes[1].set_ylabel("Link Formations")
axes[1].set_xlabel("Episode")
axes[1].legend()
axes[1].grid(True)
axes[1].set_title("Link Formations per Episode", pad=6)

plt.tight_layout()
save(fig, "05_link_dynamics")

# Plot 6: Average Round-Trip Time (RTT) per episode (successful delivery episodes only)
rtt_mask = df["avg_rtt"] > 0
fig, ax  = plt.subplots(figsize=(14, 5))
fig.suptitle("Average Round-Trip Time (successful delivery episodes only)",
             fontsize=15, fontweight="bold")

ax.scatter(ep[rtt_mask], df["avg_rtt"][rtt_mask],
           color=STYLE_PALETTE[4], s=25, alpha=0.75, zorder=3, label="Avg RTT")

if rtt_mask.sum() > 5:
    rtt_roll = df["avg_rtt"][rtt_mask].rolling(20, min_periods=1).mean()
    ax.plot(ep[rtt_mask], rtt_roll, color=STYLE_PALETTE[4],
            linewidth=2.0, label="20-ep MA")

ax.set_xlabel("Episode")
ax.set_ylabel("RTT")
ax.legend()
ax.grid(True)

plt.tight_layout()
save(fig, "06_avg_rtt")


# Plot 7: Episode Success (reward coloured by success/failure + cumulative success rate)
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle("Episode Success", fontsize=16, fontweight="bold")

cum_rate = df["success"].expanding().mean()

axes[0].scatter(ep[df["success"] == 1], df["ep_reward"][df["success"] == 1],
                color=STYLE_PALETTE[1], s=20, alpha=0.7, zorder=3,
                label="Success episodes")
axes[0].scatter(ep[df["success"] == 0], df["ep_reward"][df["success"] == 0],
                color=STYLE_PALETTE[2], s=8,  alpha=0.25, zorder=2,
                label="Failure episodes")
axes[0].set_ylabel("Episode Reward")
axes[0].legend(loc="upper right")
axes[0].grid(True)
axes[0].set_title("Reward coloured by success / failure", pad=6)

axes[1].plot(ep, cum_rate, color=STYLE_PALETTE[5], linewidth=2.0)
axes[1].fill_between(ep, cum_rate, alpha=0.15, color=STYLE_PALETTE[5])
axes[1].set_ylabel("Cumulative Success Rate")
axes[1].set_xlabel("Episode")
axes[1].set_ylim(-0.05, 1.05)
axes[1].grid(True)
axes[1].set_title("Cumulative Success Rate", pad=6)

plt.tight_layout()
save(fig, "07_success")

# Plot 8: Correlation matrix of all numeric features
numeric_cols = ["avg_reward_100", "ep_reward", "psr", "avg_rtt",
                "link_breaks", "link_formations",
                "total_delivered", "total_dropped", "total_sent", "success"]

corr = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(11, 9))
fig.suptitle("Feature Correlation Matrix", fontsize=16, fontweight="bold")

cmap = plt.cm.RdYlGn
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_xticks(range(len(numeric_cols)))
ax.set_yticks(range(len(numeric_cols)))
ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(numeric_cols, fontsize=9)

for i in range(len(numeric_cols)):
    for j in range(len(numeric_cols)):
        val = corr.values[i, j]
        color = "black" if abs(val) < 0.6 else "white"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=7.5, color=color)

plt.tight_layout()
save(fig, "08_correlation_heatmap")

# Plot 9: Summary dashboard with multiple panels (reward, PSR, delivery ratio, link dynamics, success rate)
fig = plt.figure(figsize=(18, 12))
fig.suptitle("DRL Training — Summary Dashboard", fontsize=18,
             fontweight="bold", y=1.01)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

# Panel A – rolling avg reward
ax_a = fig.add_subplot(gs[0, :2])
ax_a.plot(ep, df["avg_reward_100"], color=STYLE_PALETTE[1], linewidth=2)
ax_a.set_title("Avg Reward (100-ep)", pad=5)
ax_a.set_xlabel("Episode"); ax_a.set_ylabel("Reward"); ax_a.grid(True)

# Panel B – epsilon
ax_b = fig.add_subplot(gs[0, 2])
ax_b.plot(ep, df["epsilon"], color=STYLE_PALETTE[3], linewidth=1.8)
ax_b.set_title("Epsilon Decay", pad=5)
ax_b.set_xlabel("Episode"); ax_b.set_ylabel("ε"); ax_b.grid(True)

# Panel C – PSR rolling
ax_c = fig.add_subplot(gs[1, :2])
ax_c.fill_between(ep, psr_roll, alpha=0.2, color=STYLE_PALETTE[2])
ax_c.plot(ep, psr_roll, color=STYLE_PALETTE[2], linewidth=2)
ax_c.set_title("PSR (50-ep MA)", pad=5)
ax_c.set_xlabel("Episode"); ax_c.set_ylabel("PSR")
ax_c.set_ylim(-0.05, 1.1); ax_c.grid(True)

# Panel D – cumulative success
ax_d = fig.add_subplot(gs[1, 2])
ax_d.plot(ep, cum_rate, color=STYLE_PALETTE[5], linewidth=1.8)
ax_d.fill_between(ep, cum_rate, alpha=0.15, color=STYLE_PALETTE[5])
ax_d.set_title("Cumulative Success Rate", pad=5)
ax_d.set_xlabel("Episode"); ax_d.set_ylabel("Rate")
ax_d.set_ylim(-0.05, 1.05); ax_d.grid(True)

# Panel E – delivered vs dropped
ax_e = fig.add_subplot(gs[2, :2])
ax_e.stackplot(ep, df["total_delivered"], df["total_dropped"],
               labels=["Delivered", "Dropped"],
               colors=[STYLE_PALETTE[1], STYLE_PALETTE[2]], alpha=0.75)
ax_e.set_title("Delivered vs Dropped", pad=5)
ax_e.set_xlabel("Episode"); ax_e.set_ylabel("Packets")
ax_e.legend(loc="upper right", fontsize=8); ax_e.grid(True)

# Panel F – link breaks vs formations scatter
ax_f = fig.add_subplot(gs[2, 2])
ax_f.scatter(df["link_breaks"], df["link_formations"],
             c=ep, cmap="plasma", s=6, alpha=0.6)
ax_f.set_title("Link Breaks vs Formations", pad=5)
ax_f.set_xlabel("Breaks"); ax_f.set_ylabel("Formations"); ax_f.grid(True)

plt.tight_layout()
save(fig, "09_summary_dashboard")



print("\n  All plots saved to ./plots/")