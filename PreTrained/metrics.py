"""
metrics.py
──────────
Generates all analysis graphs from training logs and packet eval results.

Usage:
    python metrics.py                          # uses default paths
    python metrics.py --training monitor.csv   # custom training log
    python metrics.py --eval Logs/replay_packet_eval_metrics.json
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUT_DIR = "Logs/plots"
os.makedirs(OUT_DIR, exist_ok=True)

STYLE = {
    "bg":      "#0d0d17",
    "fg":      "#aaaacc",
    "grid":    "#222233",
    "cyan":    "#00FFCC",
    "red":     "#FF4466",
    "yellow":  "#FFD700",
    "purple":  "#7B68EE",
    "orange":  "#FF8C00",
}

def apply_style(fig, axes):
    fig.patch.set_facecolor(STYLE["bg"])
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        ax.set_facecolor(STYLE["bg"])
        ax.tick_params(colors=STYLE["fg"])
        ax.xaxis.label.set_color(STYLE["fg"])
        ax.yaxis.label.set_color(STYLE["fg"])
        ax.title.set_color(STYLE["fg"])
        for spine in ax.spines.values():
            spine.set_edgecolor(STYLE["grid"])
        ax.grid(color=STYLE["grid"], linewidth=0.5, linestyle="--", alpha=0.5)


# ── TRAINING CURVE ────────────────────────────────────────────────────────────
def plot_training_curve(monitor_path="Logs/training_log.csv", window=100):
    if not os.path.exists(monitor_path):
        print(f"Training log not found: {monitor_path}")
        return

    episodes, rewards, avg_100s = [], [], []
    with open(monitor_path) as f:
        for line in f:
            if line.startswith("episode") or line.startswith("#"):
                continue
            parts = line.strip().split(",")
            try:
                episodes.append(int(parts[0]))
                rewards.append(float(parts[1]))
                avg_100s.append(float(parts[2]))
            except (ValueError, IndexError):
                continue

    if not rewards:
        print("No reward data found")
        return

    episodes = np.array(episodes)
    rewards  = np.array(rewards)
    avg_100s = np.array(avg_100s)

    # detect run boundaries where episode counter resets
    boundaries = [i for i in range(1, len(episodes)) if episodes[i] < episodes[i-1]]

    # offset each run so episodes are continuous across runs
    offset = 0
    starts = [0] + boundaries
    ends   = boundaries + [len(episodes)]
    continuous = episodes.copy().astype(float)

    for idx, (s, e) in enumerate(zip(starts, ends)):
        if idx > 0:
            offset = continuous[starts[idx] - 1]  # last ep of previous run
        continuous[s:e] = episodes[s:e] + offset

    run_colours = [STYLE["cyan"], STYLE["orange"], STYLE["purple"], STYLE["yellow"]]

    fig, ax = plt.subplots(figsize=(14, 6))
    apply_style(fig, ax)

    for idx, (s, e) in enumerate(zip(starts, ends)):
        col = run_colours[idx % len(run_colours)]
        ax.scatter(continuous[s:e], rewards[s:e],
                   color=col, alpha=0.12, s=2)
        ax.plot(continuous[s:e], avg_100s[s:e],
                color=col, linewidth=2, label=f"Run {idx+1} rolling avg")

    # mark run boundaries on the continuous axis
    for b in boundaries:
        ax.axvline(continuous[b], color=STYLE["red"],
                   linewidth=1, linestyle="--", alpha=0.6,
                   label=f"New run" if b == boundaries[0] else "")

    ax.set_xlabel("Episode (continuous)")
    ax.set_ylabel("Reward")
    ax.set_title("Training Curve — Episode Reward over Time")
    ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"],
              labelcolor=STYLE["fg"])

    path = os.path.join(OUT_DIR, "training_curve.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── PSR OVER TIME ─────────────────────────────────────────────────────────────
def plot_psr_over_time(hud_data):
    """Plot PSR extracted from HUD strings across an episode."""
    psrs  = []
    steps = []

    for i, h in enumerate(hud_data):
        try:
            # HUD format: "Step  X/200  Chain: YES  PSR: 0.92  ..."
            psr_part = [p for p in h.split() if p.replace(".", "").isdigit()]
            # find PSR value — it comes after "PSR:"
            idx = h.split().index("PSR:") + 1
            psrs.append(float(h.split()[idx]))
            steps.append(i)
        except (ValueError, IndexError):
            continue

    if not psrs:
        print("Could not parse PSR from HUD data")
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    apply_style(fig, ax)

    ax.plot(steps, psrs, color=STYLE["cyan"], linewidth=1.5)
    ax.fill_between(steps, psrs, alpha=0.15, color=STYLE["cyan"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Step")
    ax.set_ylabel("PSR")
    ax.set_title("Packet Success Ratio over Episode")

    path = os.path.join(OUT_DIR, "psr_over_time.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── DELIVERED VS DROPPED ──────────────────────────────────────────────────────
def plot_delivered_vs_dropped(metrics):
    episodes  = [m["episode"]   for m in metrics]
    delivered = [m["delivered"] for m in metrics]
    dropped   = [m["dropped"]   for m in metrics]

    x     = np.arange(len(episodes))
    width = 0.6

    fig, ax = plt.subplots(figsize=(10, 5))
    apply_style(fig, ax)

    ax.bar(x, delivered, width, label="Delivered", color=STYLE["cyan"],   alpha=0.85)
    ax.bar(x, dropped,   width, label="Dropped",   color=STYLE["red"],    alpha=0.85,
           bottom=delivered)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Ep {e}" for e in episodes], rotation=45, ha="right")
    ax.set_ylabel("Packets")
    ax.set_title("Delivered vs Dropped per Episode")
    ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"], labelcolor=STYLE["fg"])

    path = os.path.join(OUT_DIR, "delivered_vs_dropped.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── PSR vs CHAIN PCT SCATTER ──────────────────────────────────────────────────
def plot_psr_vs_chain(metrics):
    chain_pcts = [m["chain_pct"] for m in metrics]
    psrs       = [m["psr"]       for m in metrics]

    fig, ax = plt.subplots(figsize=(6, 6))
    apply_style(fig, ax)

    ax.scatter(chain_pcts, psrs, color=STYLE["cyan"], s=80, alpha=0.8, edgecolors="white", linewidths=0.5)

    # trend line
    if len(chain_pcts) > 2:
        z = np.polyfit(chain_pcts, psrs, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(chain_pcts), max(chain_pcts), 100)
        ax.plot(x_line, p(x_line), color=STYLE["yellow"], linewidth=1.5, linestyle="--", label="Trend")
        ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"], labelcolor=STYLE["fg"])

    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Chain PCT")
    ax.set_ylabel("PSR")
    ax.set_title("Chain Quality vs Packet Success Ratio")

    path = os.path.join(OUT_DIR, "psr_vs_chain.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── RTT DISTRIBUTION ─────────────────────────────────────────────────────────
def plot_rtt_distribution(metrics):
    rtts = [m["avg_rtt"] for m in metrics if m["avg_rtt"] > 0]

    if not rtts:
        print("No RTT data available")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    apply_style(fig, ax)

    ax.hist(rtts, bins=15, color=STYLE["purple"], alpha=0.85, edgecolor=STYLE["bg"])
    ax.axvline(np.mean(rtts), color=STYLE["yellow"], linewidth=2,
               linestyle="--", label=f"Mean: {np.mean(rtts):.1f}")

    ax.set_xlabel("Average RTT (steps)")
    ax.set_ylabel("Episodes")
    ax.set_title("Round-Trip Time Distribution")
    ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"], labelcolor=STYLE["fg"])

    path = os.path.join(OUT_DIR, "rtt_distribution.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── PSR PER EPISODE LINE ──────────────────────────────────────────────────────
def plot_psr_per_episode(metrics):
    episodes = [m["episode"]   for m in metrics]
    psrs     = [m["psr"]       for m in metrics]
    chains   = [m["chain_pct"] for m in metrics]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    apply_style(fig, [ax1])

    ax1.plot(episodes, psrs,   color=STYLE["cyan"],   linewidth=2, marker="o", markersize=5, label="PSR")
    ax1.plot(episodes, chains, color=STYLE["orange"], linewidth=2, marker="s", markersize=5,
             linestyle="--", label="Chain PCT")

    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Ratio")
    ax1.set_title("PSR and Chain PCT per Episode")
    ax1.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"], labelcolor=STYLE["fg"])

    path = os.path.join(OUT_DIR, "psr_per_episode.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── SUMMARY DASHBOARD ─────────────────────────────────────────────────────────
def plot_dashboard(metrics, monitor_path="monitor.csv"):
    """Single figure with all key metrics."""
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor(STYLE["bg"])
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[1, 2]),
    ]
    apply_style(fig, axes)

    episodes  = [m["episode"]   for m in metrics]
    psrs      = [m["psr"]       for m in metrics]
    chains    = [m["chain_pct"] for m in metrics]
    delivered = [m["delivered"] for m in metrics]
    dropped   = [m["dropped"]   for m in metrics]
    rtts      = [m["avg_rtt"]   for m in metrics if m["avg_rtt"] > 0]

    # 1. Training curve
    ax = axes[0]
    if os.path.exists(monitor_path):
        rewards = []
        with open(monitor_path) as f:
            for line in f:
                if line.startswith("#") or line.startswith("r,"):
                    continue
                parts = line.strip().split(",")
                try:
                    rewards.append(float(parts[0]))
                except (ValueError, IndexError):
                    continue
        if rewards:
            window  = min(100, len(rewards))
            rolling = np.convolve(rewards, np.ones(window)/window, mode="valid")
            ax.plot(rolling, color=STYLE["cyan"], linewidth=1.5)
            ax.set_title("Training Reward")
            ax.set_xlabel("Episode")
            ax.set_ylabel("Avg Reward")
    else:
        ax.text(0.5, 0.5, "No monitor.csv", ha="center", va="center",
                color=STYLE["fg"], transform=ax.transAxes)
        ax.set_title("Training Reward")

    # 2. PSR + chain per episode
    ax = axes[1]
    ax.plot(episodes, psrs,   color=STYLE["cyan"],   linewidth=2, label="PSR")
    ax.plot(episodes, chains, color=STYLE["orange"], linewidth=2, linestyle="--", label="Chain PCT")
    ax.set_ylim(0, 1.05)
    ax.set_title("PSR vs Chain PCT")
    ax.set_xlabel("Episode")
    ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"], labelcolor=STYLE["fg"], fontsize=8)

    # 3. PSR vs chain scatter
    ax = axes[2]
    ax.scatter(chains, psrs, color=STYLE["cyan"], s=60, alpha=0.8, edgecolors="white", linewidths=0.4)
    if len(chains) > 2:
        z = np.polyfit(chains, psrs, 1)
        x_line = np.linspace(min(chains), max(chains), 100)
        ax.plot(x_line, np.poly1d(z)(x_line), color=STYLE["yellow"], linewidth=1.5, linestyle="--")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_title("Chain PCT vs PSR")
    ax.set_xlabel("Chain PCT")
    ax.set_ylabel("PSR")

    # 4. Delivered vs dropped
    ax = axes[3]
    x = np.arange(len(episodes))
    ax.bar(x, delivered, color=STYLE["cyan"], alpha=0.85, label="Delivered")
    ax.bar(x, dropped,   color=STYLE["red"],  alpha=0.85, bottom=delivered, label="Dropped")
    ax.set_title("Delivered vs Dropped")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Packets")
    ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"], labelcolor=STYLE["fg"], fontsize=8)

    # 5. RTT distribution
    ax = axes[4]
    if rtts:
        ax.hist(rtts, bins=min(15, len(rtts)), color=STYLE["purple"], alpha=0.85, edgecolor=STYLE["bg"])
        ax.axvline(np.mean(rtts), color=STYLE["yellow"], linewidth=2, linestyle="--",
                   label=f"Mean {np.mean(rtts):.1f}")
        ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"], labelcolor=STYLE["fg"], fontsize=8)
    ax.set_title("RTT Distribution")
    ax.set_xlabel("Avg RTT (steps)")

    # 6. Summary stats text
    ax = axes[5]
    ax.axis("off")
    avg_psr   = np.mean(psrs)
    avg_chain = np.mean(chains)
    avg_rtt   = np.mean(rtts) if rtts else 0
    total_del = sum(delivered)
    total_drp = sum(dropped)
    total_psr = total_del / (total_del + total_drp) if (total_del + total_drp) > 0 else 0

    summary = (
        f"SUMMARY\n"
        f"{'─'*28}\n"
        f"Episodes:        {len(metrics)}\n"
        f"Avg PSR:         {avg_psr:.3f}\n"
        f"Overall PSR:     {total_psr:.3f}\n"
        f"Avg Chain PCT:   {avg_chain:.3f}\n"
        f"Avg RTT:         {avg_rtt:.1f} steps\n"
        f"Total delivered: {total_del}\n"
        f"Total dropped:   {total_drp}\n"
    )
    ax.text(0.1, 0.95, summary, transform=ax.transAxes,
            color=STYLE["fg"], fontfamily="monospace", fontsize=10,
            verticalalignment="top")

    fig.suptitle("FANET Performance Dashboard", color=STYLE["fg"], fontsize=14, y=1.01)

    path = os.path.join(OUT_DIR, "dashboard.png")
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"], bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")

def plot_routing_curve(log_path="Logs/routing_ppo_training.csv"):
    if not os.path.exists(log_path):
        print(f"Routing log not found: {log_path}")
        return

    episodes, rewards, avg_rewards, psrs, avg_psrs = [], [], [], [], []
    with open(log_path) as f:
        for line in f:
            if line.startswith("episode") or line.startswith("#"):
                continue
            parts = line.strip().split(",")
            try:
                episodes.append(int(parts[0]))
                rewards.append(float(parts[1]))
                avg_rewards.append(float(parts[2]))
                psrs.append(float(parts[3]))
                avg_psrs.append(float(parts[4]))
            except (ValueError, IndexError):
                continue

    if not episodes:
        print("No data found")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    apply_style(fig, [ax1, ax2])

    # top plot — reward
    ax1.scatter(episodes, rewards,  color=STYLE["cyan"], alpha=0.12, s=2)
    ax1.plot(episodes, avg_rewards, color=STYLE["cyan"], linewidth=2,
            label="Avg reward (100 ep)")
    ax1.set_ylabel("Routing Reward")
    ax1.set_title("Routing PPO Training — Reward and PSR over Time")
    ax1.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"],
            labelcolor=STYLE["fg"])

    # bottom plot — PSR
    ax2.scatter(episodes, psrs,  color=STYLE["orange"], alpha=0.12, s=2)
    ax2.plot(episodes, avg_psrs, color=STYLE["orange"], linewidth=2,
            label="Avg PSR (100 ep)")
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("PSR")
    ax2.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"],
            labelcolor=STYLE["fg"])

    path = os.path.join(OUT_DIR, "routing_training_curve.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")

    # ── ROUTING: DELIVERED VS DROPPED OVER TRAINING ───────────────────────────────
def plot_routing_delivered_vs_dropped(log_path="Logs/routing_ppo_training.csv"):
    if not os.path.exists(log_path):
        print(f"Routing log not found: {log_path}")
        return

    episodes, delivered, dropped = [], [], []
    with open(log_path) as f:
        for line in f:
            if line.startswith("episode") or line.startswith("#"):
                continue
            parts = line.strip().split(",")
            try:
                episodes.append(int(parts[0]))
                delivered.append(int(parts[5]))
                dropped.append(int(parts[6]))
            except (ValueError, IndexError):
                continue

    if not episodes:
        print("No data found")
        return

    episodes  = np.array(episodes)
    delivered = np.array(delivered, dtype=float)
    dropped   = np.array(dropped,   dtype=float)

    window   = 100
    roll_ep  = episodes[window - 1:]
    roll_del = np.convolve(delivered, np.ones(window) / window, mode="valid")
    roll_drp = np.convolve(dropped,   np.ones(window) / window, mode="valid")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    apply_style(fig, [ax1, ax2])

    ax1.bar(episodes, delivered, color=STYLE["cyan"], alpha=0.6,
            label="Delivered", width=1.0)
    ax1.bar(episodes, dropped,   color=STYLE["red"],  alpha=0.6,
            label="Dropped",   width=1.0, bottom=delivered)
    ax1.set_ylabel("Packets")
    ax1.set_title("Delivered vs Dropped per Episode (Training)")
    ax1.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"],
               labelcolor=STYLE["fg"])

    ax2.plot(roll_ep, roll_del, color=STYLE["cyan"], linewidth=2,
             label=f"Delivered (avg {window})")
    ax2.plot(roll_ep, roll_drp, color=STYLE["red"],  linewidth=2,
             label=f"Dropped   (avg {window})")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Packets (avg)")
    ax2.set_title(f"Rolling Average — Delivered vs Dropped")
    ax2.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"],
               labelcolor=STYLE["fg"])

    path = os.path.join(OUT_DIR, "routing_delivered_vs_dropped.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── ROUTING: RTT OVER TRAINING ────────────────────────────────────────────────
def plot_routing_rtt_over_training(log_path="Logs/routing_ppo_training.csv"):
    if not os.path.exists(log_path):
        print(f"Routing log not found: {log_path}")
        return

    episodes, rtts = [], []
    with open(log_path) as f:
        for line in f:
            if line.startswith("episode") or line.startswith("#"):
                continue
            parts = line.strip().split(",")
            try:
                ep  = int(parts[0])
                rtt = float(parts[7])
                if rtt > 0:
                    episodes.append(ep)
                    rtts.append(rtt)
            except (ValueError, IndexError):
                continue

    if not episodes:
        print("No RTT data found")
        return

    episodes = np.array(episodes)
    rtts     = np.array(rtts)
    window   = min(100, len(rtts))
    roll_rtt = np.convolve(rtts, np.ones(window) / window, mode="valid")
    roll_ep  = episodes[window - 1:]

    fig, ax = plt.subplots(figsize=(14, 5))
    apply_style(fig, ax)

    ax.scatter(episodes, rtts,    color=STYLE["purple"], alpha=0.15, s=3,
               label="Episode RTT")
    ax.plot(roll_ep,    roll_rtt, color=STYLE["purple"], linewidth=2,
               label=f"Rolling avg ({window} ep)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg RTT (steps)")
    ax.set_title("Round-Trip Time over Training — Lower = Shorter Paths Found")
    ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"],
              labelcolor=STYLE["fg"])

    path = os.path.join(OUT_DIR, "routing_rtt_over_training.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── ROUTING: CHAIN PCT VS PSR SCATTER ─────────────────────────────────────────
# def plot_routing_chain_vs_psr(log_path="Logs/routing_ppo_training.csv"):
#     if not os.path.exists(log_path):
#         print(f"Routing log not found: {log_path}")
#         return

#     chain_pcts, psrs, episodes = [], [], []
#     with open(log_path) as f:
#         for line in f:
#             if line.startswith("episode") or line.startswith("#"):
#                 continue
#             parts = line.strip().split(",")
#             try:
#                 episodes.append(int(parts[0]))
#                 psrs.append(float(parts[3]))
#                 chain_pcts.append(float(parts[8]))
#             except (ValueError, IndexError):
#                 continue

#     if not episodes:
#         print("No data found")
#         return

#     episodes   = np.array(episodes)
#     psrs       = np.array(psrs)
#     chain_pcts = np.array(chain_pcts)
#     norm_ep    = (episodes - episodes.min()) / (episodes.max() - episodes.min() + 1e-6)

#     fig, ax = plt.subplots(figsize=(8, 7))
#     apply_style(fig, ax)

#     sc = ax.scatter(chain_pcts, psrs, c=norm_ep, cmap="cool", s=8, alpha=0.5)
#     cbar = plt.colorbar(sc, ax=ax)
#     cbar.set_label("Training progress (early → late)",
#                    color=STYLE["fg"], fontsize=9)
#     cbar.ax.yaxis.set_tick_params(color=STYLE["fg"])
#     plt.setp(cbar.ax.yaxis.get_ticklabels(), color=STYLE["fg"])

#     if len(chain_pcts) > 10:
#         z      = np.polyfit(chain_pcts, psrs, 1)
#         x_line = np.linspace(0, 1, 100)
#         ax.plot(x_line, np.poly1d(z)(x_line), color=STYLE["yellow"],
#                 linewidth=2, linestyle="--",
#                 label=f"Trend (slope={z[0]:.2f})")
#         ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"],
#                   labelcolor=STYLE["fg"])

#     ax.set_xlim(-0.05, 1.05)
#     ax.set_ylim(-0.05, 1.05)
#     ax.set_xlabel("Chain PCT")
#     ax.set_ylabel("PSR")
#     ax.set_title("Chain Quality vs PSR — All Training Episodes\n"
#                  "(colour = training progress: purple=early, cyan=late)")

#     path = os.path.join(OUT_DIR, "routing_chain_vs_psr.png")
#     plt.tight_layout()
#     plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
#     plt.close()
#     print(f"Saved → {path}")

def plot_routing_chain_vs_psr(log_path="Logs/routing_ppo_training.csv"):
    if not os.path.exists(log_path):
        print(f"Routing log not found: {log_path}")
        return

    chain_pcts, psrs = [], []
    with open(log_path) as f:
        for line in f:
            if line.startswith("episode") or line.startswith("#"):
                continue
            parts = line.strip().split(",")
            try:
                psrs.append(float(parts[3]))
                chain_pcts.append(float(parts[8]))
            except (ValueError, IndexError):
                continue

    if not chain_pcts:
        print("No data found")
        return

    chain_pcts = np.array(chain_pcts)
    psrs       = np.array(psrs)

    # bin into 5 meaningful buckets
    bin_edges  = [0.0, 0.4, 0.6, 0.75, 0.9, 1.01]
    bin_labels = ["0–40%", "40–60%", "60–75%", "75–90%", "90–100%"]
    groups     = []
    for i in range(len(bin_edges) - 1):
        mask = (chain_pcts >= bin_edges[i]) & (chain_pcts < bin_edges[i+1])
        groups.append(psrs[mask])

    fig, ax = plt.subplots(figsize=(11, 7))
    apply_style(fig, ax)

    positions = list(range(len(groups)))

    # violin plot
    parts = ax.violinplot(
        [g for g in groups if len(g) > 1],
        positions=[i for i, g in enumerate(groups) if len(g) > 1],
        showmedians=False, showextrema=False
    )
    for pc in parts["bodies"]:
        pc.set_facecolor(STYLE["cyan"])
        pc.set_alpha(0.3)
        pc.set_edgecolor(STYLE["cyan"])

    # box plot on top
    bp = ax.boxplot(
        [g if len(g) > 0 else np.array([0]) for g in groups],
        positions=positions,
        widths=0.35,
        patch_artist=True,
        medianprops=dict(color="white", linewidth=2.5),
        boxprops=dict(facecolor=STYLE["cyan"], alpha=0.4,
                      color=STYLE["cyan"]),
        whiskerprops=dict(color=STYLE["fg"], linewidth=1.2),
        capprops=dict(color=STYLE["fg"], linewidth=1.2),
        flierprops=dict(marker="o", color=STYLE["fg"],
                        alpha=0.3, markersize=3),
    )

    # median value labels
    for i, g in enumerate(groups):
        if len(g) > 0:
            med = np.median(g)
            ax.text(i, med + 0.03, f"{med:.2f}",
                    ha="center", fontsize=9,
                    color="white", fontweight="bold")

    # count labels below
    for i, g in enumerate(groups):
        ax.text(i, -0.06, f"n={len(g)}",
                ha="center", fontsize=8, color=STYLE["fg"])

    ax.axhline(0.5, color=STYLE["yellow"], linewidth=1,
               linestyle="--", alpha=0.5, label="PSR = 0.5")

    ax.set_xticks(positions)
    ax.set_xticklabels(bin_labels)
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel("Chain PCT Range")
    ax.set_ylabel("PSR")
    ax.set_title("PSR Distribution by Chain Quality\n"
                 "white line = median, box = IQR, whiskers = 1.5×IQR")
    ax.legend(facecolor=STYLE["bg"], edgecolor=STYLE["grid"],
              labelcolor=STYLE["fg"])

    path = os.path.join(OUT_DIR, "routing_chain_vs_psr.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── ROUTING: HOP EFFICIENCY ───────────────────────────────────────────────────
def plot_routing_hop_efficiency(log_path="Logs/routing_ppo_training.csv"):
    if not os.path.exists(log_path):
        print(f"Routing log not found: {log_path}")
        return

    episodes, psrs, rtts, delivered = [], [], [], []
    with open(log_path) as f:
        for line in f:
            if line.startswith("episode") or line.startswith("#"):
                continue
            parts = line.strip().split(",")
            try:
                ep  = int(parts[0])
                psr = float(parts[3])
                rtt = float(parts[7])
                d   = int(parts[5])
                if rtt > 0 and d > 0:
                    episodes.append(ep)
                    psrs.append(psr)
                    rtts.append(rtt)
                    delivered.append(d)
            except (ValueError, IndexError):
                continue

    if not episodes:
        print("No data with deliveries found")
        return

    episodes   = np.array(episodes)
    psrs       = np.array(psrs)
    rtts       = np.array(rtts)
    delivered  = np.array(delivered, dtype=float)
    efficiency = delivered * rtts

    window   = min(100, len(episodes))
    roll_ep  = episodes[window - 1:]
    roll_eff = np.convolve(efficiency, np.ones(window) / window, mode="valid")
    roll_psr = np.convolve(psrs,       np.ones(window) / window, mode="valid")

    fig, ax1 = plt.subplots(figsize=(14, 6))
    apply_style(fig, ax1)

    ax1.scatter(episodes, efficiency, color=STYLE["yellow"], alpha=0.1, s=3)
    ax1.plot(roll_ep, roll_eff, color=STYLE["yellow"], linewidth=2,
             label=f"Hop load avg ({window} ep)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Hop Load (delivered × RTT)", color=STYLE["yellow"])
    ax1.tick_params(axis="y", colors=STYLE["yellow"])
    ax1.set_title("Routing Efficiency — Hop Load and PSR over Training\n"
                  "(lower hop load = shorter paths found)")

    ax2 = ax1.twinx()
    ax2.set_facecolor(STYLE["bg"])
    ax2.plot(roll_ep, roll_psr, color=STYLE["cyan"], linewidth=2,
             label=f"PSR avg ({window} ep)")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("PSR", color=STYLE["cyan"])
    ax2.tick_params(axis="y", colors=STYLE["cyan"])

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               facecolor=STYLE["bg"], edgecolor=STYLE["grid"],
               labelcolor=STYLE["fg"])

    path = os.path.join(OUT_DIR, "routing_hop_efficiency.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"Saved → {path}")


# ── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--training", default="Logs/training_log.csv",
    #                     help="Path to SB3 monitor.csv")
    # parser.add_argument("--eval",     default="Logs/replay_packet_eval_dynamic2_metrics.json",
    #                     help="Path to packet eval metrics JSON")
    # parser.add_argument("--replay",   default="Logs/replay_packet_eval_dynamic2.npz",
    #                     help="Path to replay npz for HUD-based PSR plot")
    # args = parser.parse_args()

    # training curve — standalone
    # print("Generating training curve...")
    # plot_training_curve(args.training)
    # plot_routing_curve("Logs/routing_ppo_training.csv")
    # plot_routing_delivered_vs_dropped("Logs/routing_ppo_training.csv")
    # plot_routing_rtt_over_training("Logs/routing_ppo_training.csv")
    plot_routing_chain_vs_psr("Logs/routing_ppo_training.csv")
    # plot_routing_hop_efficiency("Logs/routing_ppo_training.csv")

    # # eval metrics
    # if not os.path.exists(args.eval):
    #     print(f"Eval metrics not found: {args.eval}")
    #     print("Run fanet_packet_eval.py first to generate metrics.")
    #     return

    # with open(args.eval) as f:
    #     metrics = json.load(f)

    # print(f"Loaded {len(metrics)} episode(s) of eval metrics")

    # # PSR over time from replay HUD
    # if os.path.exists(args.replay):
    #     import numpy as np
    #     data = np.load(args.replay, allow_pickle=True)
    #     print("Generating PSR over time...")
    #     plot_psr_over_time(data["hud"])

    # print("Generating delivered vs dropped...")
    # plot_delivered_vs_dropped(metrics)

    # print("Generating PSR vs chain scatter...")
    # plot_psr_vs_chain(metrics)

    # print("Generating RTT distribution...")
    # plot_rtt_distribution(metrics)

    # print("Generating PSR per episode...")
    # plot_psr_per_episode(metrics)

    # print("Generating dashboard...")
    # plot_dashboard(metrics, args.training)

    # print(f"\nAll plots saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()