"""Chained wealth of each design relative to a reference policy, from an aggregated run (no models, no tests).

The chained-equity figure of ``scripts.aggregate_walk_forward_reward`` shows levels, where designs close to equal
weight overlap. This one divides every curve by the reference's, so a line above zero is ahead of it:

    python -m scripts.plot_relative_to_reference --chained <run>/walk_forward_chained_equity.csv \\
        --reference pit_equal_weight_monthly --series pit_cashcap_full_ensemble_band="Fully invested" \\
        --controls pit_equal_weight_weekly_band="Equal weight, weekly + band" --output docs/figures/<name>.png

Up to four series, in the fixed colour order of the reference palette; controls are grey and dashed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def relative_wealth(chained: pd.DataFrame, reference: str, names: list[str]) -> pd.DataFrame:
    """Percent ahead of ``reference`` by date, one column per name (single-curve variants only)."""
    wide = {}
    for name in [reference, *names]:
        rows = chained[chained["variant"] == name]
        if rows.empty:
            raise SystemExit(f"{name} is not in the chained curves")
        if rows["policy"].nunique() != 1:
            raise SystemExit(f"{name} has several curves; plot ensembles or baselines")
        wide[name] = rows.set_index(pd.to_datetime(rows["date"]))["value"]
    table = pd.DataFrame(wide)
    return (table[names].div(table[reference], axis=0) - 1.0) * 100.0


def spread(values: list[float], gap: float) -> list[float]:
    """Label heights at least ``gap`` apart, moved as little as possible, in the order of the values."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = [values[i] for i in order]
    for _ in range(200):
        for j in range(1, len(placed)):
            short = gap - (placed[j] - placed[j - 1])
            if short > 1e-9:
                placed[j - 1] -= short / 2
                placed[j] += short / 2
    out = [0.0] * len(values)
    for j, i in enumerate(order):
        out[i] = placed[j]
    return out


def plot(table: pd.DataFrame, series: dict[str, str], controls: dict[str, str], title: str, ylabel: str, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(series) > len(COLOURS):
        raise SystemExit(f"at most {len(COLOURS)} series; use a second figure")
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=200)
    styles = {n: dict(color=c, lw=1.8) for n, c in zip(series, COLOURS)} | {
        n: dict(color="#8a8a8a", lw=1.5, ls=(0, (4, 2))) for n in controls}
    ax.axhline(0, color=INK, lw=0.9)
    labels = {**series, **controls}
    for name, label in labels.items():
        ax.plot(table.index, table[name], label=label, **styles[name])
    low, high = ax.get_ylim()
    ends = [float(table[n].iloc[-1]) for n in labels]
    for name, end, height in zip(labels, ends, spread(ends, (high - low) * 0.055)):
        ax.annotate(f"{labels[name]}  {end:+.1f}%", xy=(table.index[-1], end), xytext=(1.015, height),
                    textcoords=("axes fraction", "data"), va="center", fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle="-", relpos=(0, 0.5), color=styles[name]["color"], lw=1.2, shrinkA=1, shrinkB=0))
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.margins(x=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False, fontsize=8.5, labelcolor=MUTED)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chained", required=True)
    parser.add_argument("--reference", default="pit_equal_weight_monthly")
    parser.add_argument("--series", nargs="+", required=True, help="variant=label")
    parser.add_argument("--controls", nargs="*", default=[], help="variant=label")
    parser.add_argument("--title", default="")
    parser.add_argument("--ylabel", default="Wealth ahead of equal weight (%)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    series = dict(x.split("=", 1) for x in args.series)
    controls = dict(x.split("=", 1) for x in args.controls)
    table = relative_wealth(pd.read_csv(args.chained), args.reference, [*series, *controls])
    plot(table, series, controls, args.title, args.ylabel, Path(args.output))
    print(table.iloc[-1].round(2).to_string())


if __name__ == "__main__":
    main()
