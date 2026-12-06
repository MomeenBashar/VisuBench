"""Seeded randomized bar chart dataset generator."""

from __future__ import annotations

import random
from dataclasses import dataclass

from visubench.config import BAR_PALETTES
from visubench.schemas import BarChartSpec


@dataclass(frozen=True)
class DomainTemplate:
    title: str
    y_label: str
    unit: str
    category_pool: tuple[str, ...]
    value_scale: int  # clean nice y_max (e.g., 100, 200, 500)


DOMAIN_TEMPLATES: list[DomainTemplate] = [
    DomainTemplate(
        title="Quarterly Revenue by Region",
        y_label="Revenue ($M)",
        unit="$M",
        category_pool=("North", "South", "East", "West", "Central", "Coastal"),
        value_scale=100,
    ),
    DomainTemplate(
        title="Monthly Active Users by Product",
        y_label="Users (Thousands)",
        unit="k",
        category_pool=("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"),
        value_scale=100,
    ),
    DomainTemplate(
        title="Renewable Energy Output by Source",
        y_label="Output (GWh)",
        unit="GWh",
        category_pool=("Solar", "Wind", "Hydro", "Geothermal", "Biomass", "Tidal"),
        value_scale=200,
    ),
    DomainTemplate(
        title="Average API Latency by Service",
        y_label="Latency (ms)",
        unit="ms",
        category_pool=("Auth", "Search", "Billing", "Ingest", "Media", "Notify"),
        value_scale=250,
    ),
    DomainTemplate(
        title="Customer Satisfaction Score by Team",
        y_label="Score (Points)",
        unit="pts",
        category_pool=("Support", "Sales", "Design", "Infra", "Mobile", "Data"),
        value_scale=100,
    ),
    DomainTemplate(
        title="Warehouse Inventory by Category",
        y_label="Units (Hundreds)",
        unit="x100",
        category_pool=("Optics", "Sensors", "Cables", "Boards", "Motors", "Frames"),
        value_scale=150,
    ),
    DomainTemplate(
        title="Annual Research Grants by Department",
        y_label="Funding ($K)",
        unit="$K",
        category_pool=("Physics", "Biology", "Robotics", "Chemistry", "Math", "Geology"),
        value_scale=500,
    ),
    DomainTemplate(
        title="Weekly Shipments by Hub",
        y_label="Parcels (Thousands)",
        unit="k",
        category_pool=("Austin", "Denver", "Boston", "Seattle", "Miami", "Chicago"),
        value_scale=100,
    ),
]


def _sample_distinct_values(
    rng: random.Random,
    count: int,
    y_max: float,
) -> list[float]:
    """Generate distinct, clearly separated bar values within [18%, 78%] of y_max.

    Keeping values in [0.18 * y_max, 0.78 * y_max] guarantees:
    - Every bar is clearly visible (well above minimum pixel height)
    - Headroom exists below y_max so a single-bar boost stays on the exact same y-axis
    - Footroom exists above 0 so a single-bar drop remains visible
    - Distinct minimum spacing avoids visually ambiguous ties
    """
    min_val = int(round(y_max * 0.18))
    max_val = int(round(y_max * 0.78))
    min_gap = max(6, int(round(y_max * 0.07)))

    for _ in range(500):
        candidates = [rng.randint(min_val, max_val) for _ in range(count)]
        sorted_vals = sorted(candidates)
        if all(
            sorted_vals[i + 1] - sorted_vals[i] >= min_gap
            for i in range(len(sorted_vals) - 1)
        ):
            return [float(v) for v in candidates]

    # Deterministic spaced fallback if random sampling hit tight bounds
    step = (max_val - min_val) / max(count - 1, 1)
    vals = [float(int(round(min_val + i * step))) for i in range(count)]
    rng.shuffle(vals)
    return vals


def generate_base_chart_spec(
    seed: int,
    num_bars: int | None = None,
    show_value_labels: bool = False,
) -> BarChartSpec:
    """Create a reproducible randomized bar-chart specification."""
    rng = random.Random(seed)
    template = rng.choice(DOMAIN_TEMPLATES)
    bar_count = num_bars if num_bars is not None else rng.randint(4, 6)
    bar_count = max(4, min(bar_count, len(template.category_pool)))

    categories = list(rng.sample(template.category_pool, k=bar_count))
    y_max = float(template.value_scale)
    values = _sample_distinct_values(rng, count=bar_count, y_max=y_max)
    palette_index = rng.randrange(len(BAR_PALETTES))

    return BarChartSpec(
        title=template.title,
        y_label=template.y_label,
        unit=template.unit,
        categories=categories,
        values=values,
        y_max=y_max,
        palette_index=palette_index,
        show_value_labels=show_value_labels,
    )

