"""Reproduce Chapter 03 Figure 3-2 with equal coordinate scales."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "assets/figures/ch03/ch03-02-matrix-linear-transformation.png"
INK, BLUE, GREEN = "#0F172A", "#2563EB", "#059669"
SLATE, GRID = "#64748B", "#E2E8F0"
DPI = 300
FIGSIZE = (16, 9)
PIXEL_SIZE = (4800, 2700)


def draw_vector(ax, endpoint, title, symbol, color):
    ticks = [0, 1, 2]
    ax.set(xlim=(-0.38, 2.62), ylim=(-0.38, 2.62), xticks=ticks, yticks=ticks)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.9)
    ax.axhline(0, color=SLATE, linewidth=0.9)
    ax.axvline(0, color=SLATE, linewidth=0.9)
    ax.tick_params(length=3, labelsize=10, colors=SLATE)
    for location in ax.spines:
        ax.spines[location].set_visible(False)
    ax.set_title(title, loc="left", pad=12, fontsize=15, fontweight="bold")
    ax.set_xlabel("Coordinate 1", color=SLATE, labelpad=7)
    ax.set_ylabel("Coordinate 2", color=SLATE, labelpad=7)

    arrow = ax.annotate("", xy=endpoint, xytext=(0, 0), arrowprops={
        "arrowstyle": "-|>", "color": color, "linewidth": 2.8,
        "mutation_scale": 18, "shrinkA": 0, "shrinkB": 0,
    }, zorder=4)
    ax.scatter(0, 0, color=INK, zorder=5, s=15)
    ax.annotate("Origin", (0, 0), xytext=(5, -14), textcoords="offset points",
                color=SLATE, fontsize=9)
    ax.annotate(rf"$\mathbf{{{symbol}}}$  ({endpoint[0]:g}, {endpoint[1]:g})", endpoint,
                xytext=(5, 11), textcoords="offset points", fontsize=12, color=color)
    return arrow


def generate_figure(destination):
    W = np.array([[2, 0], [0, 0.5]], dtype=np.float64)
    x = np.array([1, 2], dtype=np.float64)
    y = W @ x
    np.testing.assert_allclose(y, [2, 1])

    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    font_family = "Inter" if "Inter" in available_fonts else "DejaVu Sans"
    with plt.rc_context({"font.family": font_family, "font.size": 11, "text.color": INK}):
        fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor="white")
        left = fig.add_axes([0.083, 0.18, 0.29, 0.57])
        right = fig.add_axes([0.627, 0.18, 0.29, 0.57])
        input_arrow = draw_vector(left, x, "Input Space", "x", BLUE)
        output_arrow = draw_vector(right, y, "Transformed Space", "y", GREEN)

        fig.text(0.5, 0.92, "Matrix as a Linear Transformation", ha="center",
                 va="center", fontsize=30, fontweight="bold")
        fig.text(0.5, 0.862, "A diagonal matrix scales each coordinate independently",
                 ha="center", fontsize=11.5, color=SLATE)
        center = fig.add_axes([0.395, 0.30, 0.21, 0.31], frameon=False)
        center.set(xlim=(0, 1), ylim=(0, 1))
        center.axis("off")
        center.text(0.5, 0.87, r"$\mathbf{y}=W\mathbf{x}$", ha="center", va="center", fontsize=20)
        center.text(0.22, 0.52, r"$W=$", ha="center", va="center", fontsize=14)
        for i, row in enumerate(W):
            for j, value in enumerate(row):
                center.text(0.52 + j * 0.22, 0.64 - i * 0.23, f"{value:g}",
                            ha="center", va="center", fontsize=14)
        for x0, x1 in [(0.41, 0.45), (0.85, 0.81)]:
            center.plot([x1, x0, x0, x1], [0.74, 0.74, 0.31, 0.31],
                        color=SLATE, linewidth=1.15)
        center.annotate("", xy=(0.91, 0.18), xytext=(0.09, 0.18),
                        arrowprops={"arrowstyle": "-|>", "color": SLATE, "linewidth": 1.2})
        for index, (factor, before, after) in enumerate(zip(W.diagonal(), x, y), 1):
            fig.text(0.5, 0.305 - 0.033 * index,
                     rf"$y_{index} = {factor:g} \times {before:g} = {after:g}$",
                     ha="center", fontsize=13, color=INK)
        fig.text(0.5, 0.058, "FIGURE 3-2   /   LINEAR TRANSFORMATIONS",
                 ha="center", fontsize=9, color=SLATE)

        fig.canvas.draw()
        assert left.get_xlim() == right.get_xlim() and left.get_ylim() == right.get_ylim()
        assert left.get_aspect() == right.get_aspect() == 1.0
        scales = [np.diag(ax.transData.get_affine().get_matrix())[:2] for ax in (left, right)]
        np.testing.assert_allclose(scales[0], scales[1])
        np.testing.assert_allclose(scales[0][0], scales[0][1])
        for arrow, endpoint in ((input_arrow, x), (output_arrow, y)):
            np.testing.assert_array_equal(arrow.xyann, (0, 0))
            np.testing.assert_array_equal(arrow.xy, endpoint)
        assert fig.canvas.get_width_height() == PIXEL_SIZE

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=DPI, facecolor="white")
        plt.close(fig)
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    result = generate_figure(args.output)
    width, height = PIXEL_SIZE
    print(f"{args.output} · {width} × {height} · y = {result.tolist()}")


if __name__ == "__main__":
    main()
