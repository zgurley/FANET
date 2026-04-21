"""
visualise.py
────────────
Reads the replay file written by main.py (Logs/replay_v2.npz) and
plays back the episode in a live matplotlib window using Gymnasium's
human-render convention (interactive ion() loop).

Run after training:
    python visualise.py                        # default replay file
    python visualise.py Logs/replay_v3.npz    # specific file
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.animation as animation

# ── visual constants (mirror what main.py uses) ──────────────────────────────
AGENT_COLOURS = [
    "#00FFCC",  # 0 = source
    "#FF4466",  # 1 = destination
    "#FFD700",  # 2 relay
    "#7B68EE",  # 3 relay
    "#FF8C00",  # 4 relay
]
OBSTACLE_COLOUR = "#2a2a35"
BG_COLOUR       = "#0d0d17"
LINK_COLOUR     = "#00FFCC55"
COMM_RANGE_ALPHA = 0.10


# ══════════════════════════════════════════════════════════════════════════════
#  Load replay
# ══════════════════════════════════════════════════════════════════════════════

def load_replay(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    return {
        "obstacle_mask":   data["obstacle_mask"],       # (H, W) bool
        "agent_positions": data["agent_positions"],     # (T, N, 2) int
        "links":           data["links"],               # (T,) object array of edge lists
        "hud":             data["hud"],                 # (T,) object array of str
        "src_idx":         int(data["src_idx"]),
        "dst_idx":         int(data["dst_idx"]),
        "comm_range":      float(data["comm_range"]),
        "num_agents":      int(data["num_agents"]),
        "grid_size":       int(data["grid_size"]),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Draw a single frame onto an Axes
# ══════════════════════════════════════════════════════════════════════════════

def draw_frame(ax, replay: dict, t: int):
    grid_size   = replay["grid_size"]
    num_agents  = replay["num_agents"]
    comm_range  = replay["comm_range"]
    obstacle    = replay["obstacle_mask"]
    positions   = replay["agent_positions"][t]   # (N, 2)
    links       = replay["links"][t]             # list of (i, j) tuples
    hud_text    = replay["hud"][t]
    src_idx     = replay["src_idx"]
    dst_idx     = replay["dst_idx"]

    ax.cla()
    ax.set_facecolor(BG_COLOUR)
    ax.set_xlim(-0.5, grid_size - 0.5)
    ax.set_ylim(-0.5, grid_size - 0.5)
    ax.set_aspect("equal")
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_edgecolor("#222233")

    # grid lines
    for v in range(grid_size):
        ax.axvline(v - 0.5, color="#111122", lw=0.3, zorder=0)
        ax.axhline(v - 0.5, color="#111122", lw=0.3, zorder=0)

    # obstacles
    for ox, oy in np.argwhere(obstacle):
        ax.add_patch(plt.Rectangle(
            (oy - 0.5, ox - 0.5), 1, 1,
            color=OBSTACLE_COLOUR, zorder=1))

    # comm-range rings (relay drones only — src/dst are fixed)
    for i in range(num_agents):
        if i in (src_idx, dst_idx):
            continue
        loc = positions[i]
        colour = AGENT_COLOURS[i % len(AGENT_COLOURS)]
        ax.add_patch(plt.Circle(
            (loc[1], loc[0]), comm_range,
            color=colour, fill=False,
            alpha=COMM_RANGE_ALPHA, lw=0.8, ls="--", zorder=2))

    # active links
    for (i, j) in links:
        xi, yi = positions[i][1], positions[i][0]
        xj, yj = positions[j][1], positions[j][0]
        ax.plot([xi, xj], [yi, yj],
                color=LINK_COLOUR, lw=1.4, zorder=3, solid_capstyle="round")

    # agents
    role_label = {src_idx: "SRC", dst_idx: "DST"}
    role_marker = {src_idx: "*", dst_idx: "D"}
    role_ms     = {src_idx: 15, dst_idx: 14}

    for i, loc in enumerate(positions):
        colour = AGENT_COLOURS[i % len(AGENT_COLOURS)]
        x, y   = loc[1], loc[0]

        # glow halo
        ax.add_patch(plt.Circle(
            (x, y), 0.44, color=colour, alpha=0.22, zorder=4))

        marker = role_marker.get(i, "^")
        ms     = role_ms.get(i, 11)
        ax.plot(x, y, marker=marker, color=colour,
                markersize=ms, zorder=6,
                markeredgecolor="white", markeredgewidth=0.5)

        lbl = role_label.get(i, str(i))
        ax.text(x, y + 0.62, lbl,
                ha="center", va="bottom",
                fontsize=6.5, color=colour, fontweight="bold",
                path_effects=[pe.withStroke(linewidth=1.5, foreground="black")],
                zorder=7)

    # HUD title
    ax.set_title(hud_text, fontsize=8, color="#aaaacc",
                 fontfamily="monospace", pad=4)

    # legend
    patches = []
    for i in range(num_agents):
        role  = {src_idx: "Source", dst_idx: "Dest"}.get(i, f"Relay {i - 1}")
        patches.append(mpatches.Patch(
            color=AGENT_COLOURS[i % len(AGENT_COLOURS)], label=role))
    ax.legend(handles=patches, loc="lower right",
              fontsize=6, framealpha=0.3,
              labelcolor="white", facecolor="#111122", edgecolor="#333355")


# ══════════════════════════════════════════════════════════════════════════════
#  Live human-mode playback
# ══════════════════════════════════════════════════════════════════════════════

def play_human(replay: dict, fps: int = 8):
    """
    Gymnasium-style human render: a single interactive window that
    updates frame-by-frame at `fps` frames per second.
    Press Ctrl-C or close the window to stop.
    """
    T = replay["agent_positions"].shape[0]

    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor(BG_COLOUR)
    fig.tight_layout(pad=1.5)

    interval_s = 1.0 / fps

    try:
        for t in range(T):
            draw_frame(ax, replay, t)
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(interval_s)
    except KeyboardInterrupt:
        pass

    plt.ioff()
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
#  Optionally save as GIF instead of live playback
# ══════════════════════════════════════════════════════════════════════════════

def save_gif(replay: dict, out_path: str = "episode.gif", fps: int = 8):
    T = replay["agent_positions"].shape[0]

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor(BG_COLOUR)
    fig.tight_layout(pad=1.2)

    def update(t):
        draw_frame(ax, replay, t)
        return ax.get_children()

    ani = animation.FuncAnimation(
        fig, update, frames=T, interval=int(1000 / fps), blit=False)

    ani.save(out_path, writer="pillow", fps=fps)
    plt.close(fig)
    print(f"Saved → {out_path}  ({T} frames @ {fps} fps)")


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    replay_path = sys.argv[1] if len(sys.argv) > 1 else "Logs/replay_v2.npz"

    print(f"Loading replay: {replay_path}")
    replay = load_replay(replay_path)

    T = replay["agent_positions"].shape[0]
    print(f"  Grid size  : {replay['grid_size']}×{replay['grid_size']}")
    print(f"  Agents     : {replay['num_agents']}")
    print(f"  Steps      : {T}")

    # ── choose mode ──────────────────────────────────────────────────────────
    # Switch to save_gif(...) if you are on a headless server.
    play_human(replay, fps=8)
    # save_gif(replay, out_path="episode.gif", fps=8)