import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.animation as animation

AGENT_COLOURS = [
    "#00FFCC",
    "#FF4466",
    "#FFD700",
    "#7B68EE",
    "#FF8C00",
]

OBSTACLE_COLOUR = "#2a2a35"
BG_COLOUR       = "#0d0d17"
LINK_COLOUR     = "#00FFCC55"
COMM_RANGE_ALPHA = 0.10


# -----------------------------
# LOAD REPLAY (ROBUST VERSION)
# -----------------------------
def load_replay(path: str):
    data = np.load(path, allow_pickle=True)

    replay = {
        "agent_positions": data["agent_positions"],
        "links": data["links"],
        "hud": data["hud"],
        "grid_size": int(data["grid_size"]),
        "num_agents": int(data["num_agents"]),
        "comm_range": float(data["comm_range"]),
    }

    # Optional fields (safe handling)
    if "src_idx" in data:
        replay["src_idx"] = int(data["src_idx"])
    else:
        replay["src_idx"] = int(data["num_agents"]) - 2

    if "dst_idx" in data:
        replay["dst_idx"] = int(data["dst_idx"])
    else:
        replay["dst_idx"] = int(data["num_agents"]) - 1

    return replay


# -----------------------------
# DRAW FRAME
# -----------------------------
def draw_frame(ax, replay: dict, t: int):
    grid_size  = replay["grid_size"]
    num_agents = replay["num_agents"]
    comm_range = replay["comm_range"]

    positions = replay["agent_positions"][t]
    links     = replay["links"][t]
    hud_text  = replay["hud"][t]

    src_idx = replay.get("src_idx", num_agents - 2)
    dst_idx = replay.get("dst_idx", num_agents - 1)

    src = positions[src_idx]
    dst = positions[dst_idx]

    ax.cla()
    ax.set_facecolor(BG_COLOUR)
    ax.set_xlim(-0.5, grid_size - 0.5)
    ax.set_ylim(-0.5, grid_size - 0.5)
    ax.set_aspect("equal")

    ax.tick_params(left=False, bottom=False,
                   labelleft=False, labelbottom=False)

    for spine in ax.spines.values():
        spine.set_edgecolor("#222233")

    # grid
    for v in range(grid_size):
        ax.axvline(v - 0.5, color="#111122", lw=0.3, zorder=0)
        ax.axhline(v - 0.5, color="#111122", lw=0.3, zorder=0)

    # LINKS
    for (i, j) in links:
        xi, yi = positions[i][1], positions[i][0]
        xj, yj = positions[j][1], positions[j][0]
        ax.plot([xi, xj], [yi, yj],
                color=LINK_COLOUR, lw=1.4, zorder=3)

    # SRC / DST
    ax.scatter(src[1], src[0], c="lime", s=140, marker="*", zorder=8)
    ax.scatter(dst[1], dst[0], c="red", s=140, marker="X", zorder=8)

    ax.text(src[1], src[0] + 0.6, "SRC", color="lime",
            ha="center", fontsize=7)
    ax.text(dst[1], dst[0] + 0.6, "DST", color="red",
            ha="center", fontsize=7)

    src_idx = replay.get("src_idx", num_agents - 2)
    dst_idx = replay.get("dst_idx", num_agents - 1)

    for i, loc in enumerate(positions):
        if i == src_idx or i == dst_idx:
            continue   # src and dst drawn separately below
        x, y = loc[1], loc[0]
        colour = AGENT_COLOURS[i % len(AGENT_COLOURS)]
        ax.add_patch(plt.Circle((x, y), 0.4, color=colour, alpha=0.25, zorder=4))
        ax.plot(x, y, marker="o", color=colour, markersize=10,
                markeredgecolor="white", markeredgewidth=0.5, zorder=6)
        ax.text(x, y + 0.55, str(i), ha="center", fontsize=6, color=colour, zorder=7)

    # Visualize packets
    if "packets" in replay and t < len(replay["packets"]):
        for entry in replay["packets"][t]:
            xi, yi, xj, yj, progress, is_ack = entry
            px = xi + (xj - xi) * progress
            py = yi + (yj - yi) * progress
            colour = "#FF4466" if is_ack else "#FFFFFF"
            ax.plot(px, py, marker="o", color=colour, markersize=6, zorder=9)
            # draw a line showing the packet's path
            ax.plot([xi, xj], [yi, yj],
                    color=colour, lw=0.8, alpha=0.4,
                    linestyle="dashed", zorder=8)

    # HUD
    ax.set_title(hud_text,
                 fontsize=8,
                 color="#aaaacc",
                 fontfamily="monospace",
                 pad=4)


# -----------------------------
# PLAYBACK
# -----------------------------
def play_human(replay: dict, fps: int = 8):
    T = replay["agent_positions"].shape[0]

    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor(BG_COLOUR)
    fig.tight_layout(pad=1.5)

    dt = 1.0 / fps

    try:
        for t in range(T):
            draw_frame(ax, replay, t)
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(dt)
    except KeyboardInterrupt:
        pass

    plt.ioff()
    plt.show()


# -----------------------------
# GIF EXPORT
# -----------------------------
def save_gif(replay: dict, out_path="episode.gif", fps=8):
    T = replay["agent_positions"].shape[0]

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor(BG_COLOUR)

    def update(t):
        draw_frame(ax, replay, t)

    ani = animation.FuncAnimation(
        fig, update, frames=T, interval=1000 // fps
    )

    ani.save(out_path, writer="pillow", fps=fps)
    plt.close(fig)
    print(f"Saved → {out_path}")


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    replay_path = sys.argv[1] if len(sys.argv) > 1 else "Logs/replay_packet_eval_dynamic2.npz"

    print(f"Loading replay: {replay_path}")
    replay = load_replay(replay_path)

    print(f"Grid: {replay['grid_size']} | Agents: {replay['num_agents']}")

    play_human(replay, fps=8)