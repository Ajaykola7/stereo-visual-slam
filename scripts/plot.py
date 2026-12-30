"""Draw the trajectory, the map and the error along the drive.

    python3 scripts/plot.py --truth 07.txt --full out --open out_no_loops --target docs/kitti07.png

--full is a folder written by run.py, --open one written by run.py --no-loops.
"""

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from vslam.kitti import aligned, read_poses  # noqa: E402

INK, MUTED, BLUE, ORANGE = "#1f2328", "#6e7781", "#1f6feb", "#d9730d"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--full", required=True)
    parser.add_argument("--open", required=True)
    parser.add_argument("--target", required=True)
    arguments = parser.parse_args()
    full, open_loop = (read_poses(pathlib.Path(f) / "trajectory.txt") for f in (arguments.full, arguments.open))
    truth = read_poses(arguments.truth)[: len(full)]
    points = np.load(pathlib.Path(arguments.full) / "map.npz")["points"]
    points = points[(points[:, 1] > -12) & (points[:, 1] < 4)]

    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#d0d7de"})
    figure = plt.figure(figsize=(12.5, 9), facecolor="white")
    grid = figure.add_gridspec(2, 2, height_ratios=[3, 1], hspace=0.18, wspace=0.05)
    left, right, bottom = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[1, :])

    left.scatter(points[:, 0], points[:, 2], s=0.25, color="#57606a", linewidths=0, rasterized=True)
    left.plot(full[:, 0, 3], full[:, 2, 3], color=ORANGE, lw=1.8)
    left.set_title("The map it built, seen from above", loc="left", fontsize=11)
    for path, colour, name, width in ((truth[:, :3, 3], INK, "True path", 3.2), (aligned(truth, open_loop), BLUE, "Without loop closure", 1.5),
                                      (aligned(truth, full), ORANGE, "Full system", 1.5)):
        right.plot(path[:, 0], path[:, 2], color=colour, lw=width, label=name, alpha=0.35 if colour == INK else 1.0)
    right.set_title("Estimated and true path", loc="left", fontsize=11)
    right.legend(frameon=False, loc="lower left")
    for axis in (left, right):
        axis.set_xlim(truth[:, 0, 3].min() - 35, truth[:, 0, 3].max() + 35)
        axis.set_ylim(truth[:, 2, 3].min() - 60, truth[:, 2, 3].max() + 35)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
    x, y = left.get_xlim()[0] + 8, left.get_ylim()[0] + 8
    left.plot([x, x + 50], [y, y], color=INK, lw=2)
    left.text(x + 25, y + 4, "50 m", ha="center", fontsize=9)

    driven = np.r_[0, np.cumsum(np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1))]
    for path, colour, name in ((open_loop, BLUE, "Without loop closure"), (full, ORANGE, "Full system")):
        error = np.linalg.norm(aligned(truth, path) - truth[:, :3, 3], axis=1)
        bottom.plot(driven, error, color=colour, lw=1.8, label=f"{name} (RMS {np.sqrt((error ** 2).mean()):.2f} m)")
    bottom.set_xlim(0, driven[-1])
    bottom.set_ylim(0, None)
    bottom.set_xlabel("Distance driven (m)")
    bottom.set_title("Position error (m)", loc="left", fontsize=11)
    bottom.grid(axis="y", color="#eaeef2")
    bottom.spines[["top", "right"]].set_visible(False)
    bottom.legend(frameon=False, loc="upper center", ncol=2)
    pathlib.Path(arguments.target).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.target, dpi=110, bbox_inches="tight", metadata={"Software": None})


if __name__ == "__main__":
    main()
