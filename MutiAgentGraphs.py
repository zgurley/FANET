from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Model definitions ────────────────────────────────────────────────────────
MODELS = [
    {"path": "Logs/metrics_V1.csv",                  "label": "DQN"},
    {"path": "Logs/metrics_V5.csv",                  "label": "Dual Head DQN"},
    {"path": "Logs/metrics_V10.csv",                 "label": "Separate DQN"},
    {"path": "Logs/base_data.csv",                 "label": "Base Data"},
]

OUTPUT_DIR = Path("Plots/comparison/base")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
STYLE_BG      = "#0d1117"
STYLE_FG      = "#e6edf3"
STYLE_GRID    = "#21262d"
STYLE_PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff"]
#                  Model 0     Model 1    Model 2    Model 3

plt.rcParams.update({
    "figure.facecolor": STYLE_BG,
    "axes.facecolor":   STYLE_BG,
    "axes.edgecolor":   STYLE_GRID,
    "axes.labelcolor":  STYLE_FG,
    "axes.titlecolor":  STYLE_FG,
    "xtick.color":      STYLE_FG,
    "ytick.color":      STYLE_FG,
    "text.color":       STYLE_FG,
    "grid.color":       STYLE_GRID,
    "grid.linestyle":   "--",
    "grid.alpha":       0.6,
    "legend.facecolor": "#161b22",
    "legend.edgecolor": STYLE_GRID,
    "font.family":      "monospace",
})

# ── Load data ─────────────────────────────────────────────────────────────────
MAX_EPISODES = 1000

dfs = []
for m in MODELS:
    df = pd.read_csv(m["path"])
    df.columns = df.columns.str.strip()
    if MAX_EPISODES is not None:
        df = df.head(MAX_EPISODES).copy()
        df["episode"] = range(len(df))
    df["_label"] = m["label"]
    dfs.append(df)
    print(f"  Loaded {m['label']:20s} — {len(df):>5} episodes | cols: {list(df.columns)}")

X_LABEL = "Episode"

# ── Helpers ───────────────────────────────────────────────────────────────────
def save(fig, name):
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=STYLE_BG)
    print(f"  Saved → {path}")
    plt.close(fig)


def has_col(df, col):
    """Return True if col exists and is not all-NaN."""
    return col in df.columns and df[col].notna().any()


def plot_line(ax, col, roll_window=50, alpha_raw=0.0, ylabel=None, title=None,
              ylim=None, fill=False):
    """Overlay a rolling-mean line for `col` across all models.
    Models that don't have the column are silently skipped."""
    plotted = False
    for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
        if not has_col(df, col):
            print(f"    ⚠  '{col}' not found in {m['label']} — skipping")
            continue
        raw    = df[col]
        x      = df["episode"]
        rolled = raw.rolling(roll_window, min_periods=1).mean()
        if alpha_raw > 0:
            ax.plot(x, raw, color=c, alpha=alpha_raw, linewidth=0.7)
        if fill:
            ax.fill_between(x, rolled, alpha=0.12, color=c)
        ax.plot(x, rolled, color=c, linewidth=2.0, label=m["label"])
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, f"No data for '{col}'",
                transform=ax.transAxes, ha="center", va="center",
                color=STYLE_FG, fontsize=11)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=6)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel(X_LABEL)
    ax.legend(loc="upper left")
    ax.grid(True)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 – Reward overview + epsilon decay
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                          gridspec_kw={"height_ratios": [3, 1]})
fig.suptitle("Reward Overview", fontsize=16, fontweight="bold", y=1.01)

plot_line(axes[0], "avg_reward_100", roll_window=50,
          ylabel="Reward", title="Rolling-Average Reward (100-ep window)")
axes[0].axhline(0, color=STYLE_FG, linewidth=0.5, linestyle=":")

plot_line(axes[1], "epsilon", roll_window=1,
          ylabel="Epsilon", title="")
axes[1].set_title("Epsilon Decay", pad=4)

plt.tight_layout()
save(fig, "01_reward_overview")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 – Packet Success Rate (PSR)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
fig.suptitle("Packet Success Rate (PSR)", fontsize=16, fontweight="bold")
plot_line(ax, "psr", roll_window=50, alpha_raw=0.0, fill=True,
          ylabel="PSR", title="PSR — 50-ep rolling mean", ylim=(-0.05, 1.1))
save(fig, "02_psr")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 – Delivery Ratio (delivered / sent)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
fig.suptitle("Delivery Ratio (delivered / sent)", fontsize=16, fontweight="bold")

for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
    if not (has_col(df, "total_delivered") and has_col(df, "total_sent")):
        print(f"    ⚠  delivery ratio cols missing in {m['label']} — skipping")
        continue
    ratio  = df["total_delivered"] / df["total_sent"].replace(0, np.nan)
    rolled = ratio.rolling(50, min_periods=1).mean()
    ax.fill_between(df["episode"], rolled, alpha=0.12, color=c)
    ax.plot(df["episode"], rolled, color=c, linewidth=2.0, label=m["label"])

ax.set_xlabel(X_LABEL)
ax.set_ylabel("Delivery Ratio")
ax.set_ylim(-0.05, 1.1)
ax.legend(loc="upper left")
ax.grid(True)
save(fig, "03_delivery_ratio")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 – Packets Delivered vs Dropped  (one subplot per model)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=False)
fig.suptitle("Packets Delivered vs Dropped — per model", fontsize=16,
             fontweight="bold", y=1.01)

for ax, df, m in zip(axes.flat, dfs, MODELS):
    if has_col(df, "total_delivered") and has_col(df, "total_dropped"):
        ax.stackplot(df["episode"],
                     df["total_delivered"], df["total_dropped"],
                     labels=["Delivered", "Dropped"],
                     colors=[STYLE_PALETTE[1], STYLE_PALETTE[2]],
                     alpha=0.75)
        ax.legend(loc="upper right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No packet data", transform=ax.transAxes,
                ha="center", va="center", color=STYLE_FG, fontsize=11)
    ax.set_title(m["label"], pad=5)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel("Packet Count")
    ax.grid(True)

plt.tight_layout()
save(fig, "04_delivered_vs_dropped")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 – Link Dynamics
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle("Link Dynamics", fontsize=16, fontweight="bold")

plot_line(axes[0], "link_breaks", roll_window=30,
          ylabel="Link Breaks", title="Link Breaks — 30-ep MA")
plot_line(axes[1], "link_formations", roll_window=30,
          ylabel="Link Formations", title="Link Formations — 30-ep MA")

plt.tight_layout()
save(fig, "05_link_dynamics")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 6 – Average RTT
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
fig.suptitle("Average Round-Trip Time (successful delivery episodes only)",
             fontsize=15, fontweight="bold")

for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
    if not has_col(df, "avg_rtt"):
        print(f"    ⚠  'avg_rtt' not found in {m['label']} — skipping")
        continue
    mask = df["avg_rtt"] > 0
    ax.scatter(df["episode"][mask], df["avg_rtt"][mask],
               color=c, s=18, alpha=0.55, zorder=3, label=m["label"])
    if mask.sum() > 5:
        rolled = df["avg_rtt"][mask].rolling(20, min_periods=1).mean()
        ax.plot(df["episode"][mask], rolled, color=c, linewidth=2.0)

ax.set_xlabel(X_LABEL)
ax.set_ylabel("RTT")
ax.legend(loc="upper right")
ax.grid(True)
save(fig, "06_avg_rtt")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 7 – Cumulative Success Rate
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
fig.suptitle("Cumulative Success Rate", fontsize=16, fontweight="bold")

for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
    if not has_col(df, "success"):
        print(f"    ⚠  'success' not found in {m['label']} — skipping")
        continue
    cum_rate = df["success"].expanding().mean()
    ax.fill_between(df["episode"], cum_rate, alpha=0.12, color=c)
    ax.plot(df["episode"], cum_rate, color=c, linewidth=2.0, label=m["label"])

ax.set_xlabel(X_LABEL)
ax.set_ylabel("Cumulative Success Rate")
ax.set_ylim(-0.05, 1.05)
ax.legend(loc="upper left")
ax.grid(True)
save(fig, "07_success_rate")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 8 – Correlation heatmaps  (one per model, 2×2 grid)
# ─────────────────────────────────────────────────────────────────────────────
NUMERIC_COLS = ["avg_reward_100", "ep_reward", "psr", "avg_rtt",
                "link_breaks", "link_formations",
                "total_delivered", "total_dropped", "total_sent", "success"]

fig, axes = plt.subplots(2, 2, figsize=(18, 14))
fig.suptitle("Feature Correlation Matrices — per model", fontsize=16,
             fontweight="bold", y=1.01)

cmap = plt.cm.RdYlGn

for ax, df, m in zip(axes.flat, dfs, MODELS):
    # Only use columns that actually exist in this model's CSV
    available = [c for c in NUMERIC_COLS if has_col(df, c)]
    if len(available) < 2:
        ax.text(0.5, 0.5, "Insufficient columns\nfor correlation",
                transform=ax.transAxes, ha="center", va="center",
                color=STYLE_FG, fontsize=11)
        ax.set_title(m["label"], pad=5)
        continue
    corr = df[available].corr()
    im   = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(m["label"], pad=5)
    ax.set_xticks(range(len(available)))
    ax.set_yticks(range(len(available)))
    ax.set_xticklabels(available, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(available, fontsize=7)
    for i in range(len(available)):
        for j in range(len(available)):
            val   = corr.values[i, j]
            color = "black" if abs(val) < 0.6 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6.5, color=color)

plt.tight_layout()
save(fig, "08_correlation_heatmaps")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 9 – Summary dashboard
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
fig.suptitle("DRL Training — Comparison Summary Dashboard",
             fontsize=18, fontweight="bold", y=1.01)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

# A – avg reward
ax_a = fig.add_subplot(gs[0, :2])
for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
    if has_col(df, "avg_reward_100"):
        ax_a.plot(df["episode"], df["avg_reward_100"].rolling(50, min_periods=1).mean(),
                  color=c, linewidth=2, label=m["label"])
ax_a.set_title("Avg Reward (100-ep)", pad=5)
ax_a.set_xlabel(X_LABEL); ax_a.set_ylabel("Reward")
ax_a.legend(fontsize=8); ax_a.grid(True)

# B – epsilon
ax_b = fig.add_subplot(gs[0, 2])
for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
    if has_col(df, "epsilon"):
        ax_b.plot(df["episode"], df["epsilon"], color=c, linewidth=1.6, label=m["label"])
ax_b.set_title("Epsilon Decay", pad=5)
ax_b.set_xlabel(X_LABEL); ax_b.set_ylabel("ε")
ax_b.legend(fontsize=8); ax_b.grid(True)

# C – PSR rolling
ax_c = fig.add_subplot(gs[1, :2])
for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
    if has_col(df, "psr"):
        rolled = df["psr"].rolling(50, min_periods=1).mean()
        ax_c.fill_between(df["episode"], rolled, alpha=0.12, color=c)
        ax_c.plot(df["episode"], rolled, color=c, linewidth=2, label=m["label"])
ax_c.set_title("PSR (50-ep MA)", pad=5)
ax_c.set_xlabel(X_LABEL); ax_c.set_ylabel("PSR")
ax_c.set_ylim(-0.05, 1.1); ax_c.legend(fontsize=8); ax_c.grid(True)

# D – cumulative success
ax_d = fig.add_subplot(gs[1, 2])
for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
    if has_col(df, "success"):
        cum = df["success"].expanding().mean()
        ax_d.fill_between(df["episode"], cum, alpha=0.12, color=c)
        ax_d.plot(df["episode"], cum, color=c, linewidth=1.8, label=m["label"])
ax_d.set_title("Cumulative Success Rate", pad=5)
ax_d.set_xlabel(X_LABEL); ax_d.set_ylabel("Rate")
ax_d.set_ylim(-0.05, 1.05); ax_d.legend(fontsize=8); ax_d.grid(True)

# E – delivery ratio
ax_e = fig.add_subplot(gs[2, :2])
for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
    if has_col(df, "total_delivered") and has_col(df, "total_sent"):
        ratio  = df["total_delivered"] / df["total_sent"].replace(0, np.nan)
        rolled = ratio.rolling(50, min_periods=1).mean()
        ax_e.fill_between(df["episode"], rolled, alpha=0.12, color=c)
        ax_e.plot(df["episode"], rolled, color=c, linewidth=2, label=m["label"])
ax_e.set_title("Delivery Ratio (50-ep MA)", pad=5)
ax_e.set_xlabel(X_LABEL); ax_e.set_ylabel("Ratio")
ax_e.set_ylim(-0.05, 1.1); ax_e.legend(fontsize=8, loc="upper right"); ax_e.grid(True)

# F – link breaks vs formations scatter
ax_f = fig.add_subplot(gs[2, 2])
for df, m, c in zip(dfs, MODELS, STYLE_PALETTE):
    if has_col(df, "link_breaks") and has_col(df, "link_formations"):
        ax_f.scatter(df["link_breaks"], df["link_formations"],
                     color=c, s=5, alpha=0.45, label=m["label"])
ax_f.set_title("Link Breaks vs Formations", pad=5)
ax_f.set_xlabel("Breaks"); ax_f.set_ylabel("Formations")
ax_f.legend(fontsize=8); ax_f.grid(True)

plt.tight_layout()
save(fig, "09_summary_dashboard")

print("\n  All plots saved to", OUTPUT_DIR)