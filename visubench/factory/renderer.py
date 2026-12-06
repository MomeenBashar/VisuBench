"""Deterministic Matplotlib + Pillow bar chart renderer."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless deterministic rendering backend

import matplotlib.pyplot as plt
from PIL import Image

from visubench.config import BAR_PALETTES, CHART_DPI, CHART_HEIGHT_PX, CHART_WIDTH_PX
from visubench.schemas import BarChartSpec


def render_bar_chart(spec: BarChartSpec, output_path: Path) -> Path:
    """Render a crisp, high-contrast bar chart PNG from a BarChartSpec.

    Design invariants:
    - Fixed canvas dimensions (CHART_WIDTH_PX x CHART_HEIGHT_PX)
    - Fixed y-axis limits [0, spec.y_max] so counterfactual pairs keep identical scale
    - Achromatic background, spines, gridlines, and typography; saturated bars only
    - Returns ONLY the saved PNG path (no coordinate metadata leaked to verifier)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig_w = CHART_WIDTH_PX / CHART_DPI
    fig_h = CHART_HEIGHT_PX / CHART_DPI

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=CHART_DPI)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFAFA")

    palette = BAR_PALETTES[spec.palette_index % len(BAR_PALETTES)]
    colors = [palette[i % len(palette)] for i in range(len(spec.categories))]

    x_positions = list(range(len(spec.categories)))
    ax.bar(
        x_positions,
        spec.values,
        width=0.56,
        color=colors,
        edgecolor="none",
        zorder=3,
    )

    ax.set_ylim(0, spec.y_max)
    ax.set_xlim(-0.65, len(spec.categories) - 0.35)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(spec.categories, fontsize=12, fontweight="bold", color="#1F2937")
    ax.tick_params(axis="y", labelsize=11, colors="#374151")
    ax.tick_params(axis="x", length=0, pad=8)

    ax.set_ylabel(spec.y_label, fontsize=12, fontweight="bold", color="#1F2937", labelpad=10)
    ax.set_title(spec.title, fontsize=15, fontweight="bold", color="#111827", pad=16)

    # Clean horizontal gridlines strictly behind bars
    ax.yaxis.grid(True, linestyle="--", linewidth=0.9, color="#D1D5DB", zorder=1)
    ax.set_axisbelow(True)

    # Clean monochrome axes spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4B5563")
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_color("#4B5563")
    ax.spines["bottom"].set_linewidth(1.2)

    if spec.show_value_labels:
        for x_pos, val in zip(x_positions, spec.values):
            ax.text(
                x_pos,
                val + spec.y_max * 0.018,
                f"{int(round(val))}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#111827",
                zorder=4,
            )

    fig.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.14)
    fig.savefig(output_path, dpi=CHART_DPI, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Normalize via Pillow to guarantee clean RGB PNG format with exact pixel dimensions
    with Image.open(output_path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (CHART_WIDTH_PX, CHART_HEIGHT_PX):
            rgb = rgb.resize((CHART_WIDTH_PX, CHART_HEIGHT_PX), Image.Resampling.LANCZOS)
        rgb.save(output_path, format="PNG")

    return output_path

