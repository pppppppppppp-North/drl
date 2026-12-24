"""How much of a planted signal each arm uses, as a share of trading it directly (no models, no tests).

Reads the output of ``scripts.planted_signal_checks``. Large dots are the seven-year means of the single models; small
dots are the validation years. 100% is the direct rule's tilt on the same signal and schedule.

    python -m scripts.plot_planted_signal --run-dir <combined run> --output docs/figures/<name>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.plot_relative_to_reference import COLOURS, GRID, INK, MUTED

ARMS = {"planted_000": "Noise only, monthly", "planted_005": "0.05 (realistic), monthly", "planted_010": "0.10, monthly",
        "planted_020": "0.20 (strong), monthly", "planted_040_20k": "0.40 (obvious), monthly, short training",
        "planted_020_daily": "0.20, weekly, daily training steps", "planted_020_weekly_20k": "0.20, weekly, decision steps"}


def shares(run_dir: Path) -> pd.DataFrame:
    """Seed-mean tilt by arm and year, in percent of the direct rule's mean tilt."""
    use = pd.read_csv(run_dir / "planted_signal_use.csv")
    verdicts = pd.read_csv(run_dir / "planted_signal_verdicts.csv").set_index("variant")
    tilt = use[use["kind"] == "single"].groupby(["variant", "fold"])["signal_tilt"].mean().unstack().loc[list(ARMS)]
    rule = verdicts["mean_tilt"] / verdicts["share_of_yardstick"]
    return tilt.div(rule.loc[list(ARMS)], axis=0) * 100.0


def plot(table: pd.DataFrame, needed: float, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.9), dpi=200)
    for row, name in enumerate(table.index):
        colour = MUTED if name == "planted_000" else COLOURS[0]
        mean = table.loc[name].mean()
        ax.scatter(table.loc[name], [row] * table.shape[1], s=22, color=colour, alpha=0.35, linewidths=0, zorder=2)
        ax.scatter([mean], [row], s=95, color=colour, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(15, row, f"{mean:.1f}%".replace("-", "−"), va="center", ha="left", color=INK, fontsize=10.5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    for x, text, align in ((needed, "needed to count as use (10%)", "left"), (100.0, "trades the signal directly", "right")):
        ax.axvline(x, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(x + (1 if align == "left" else -1), -0.75, text, ha=align, va="center", color=INK, fontsize=9.5)
    ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
    ax.set_yticks(range(len(table)), [ARMS[n] for n in table.index], color=INK, fontsize=10.5)
    ax.text(-10, -0.75, "Signal strength, how often it decides", ha="right", va="center", color=MUTED, fontsize=9.5)
    ax.set_ylim(len(table) - 0.5, -1.15)
    ax.set_xlim(-9, 104)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)], color=MUTED)
    ax.set_xlabel("Signal used, as a share of trading it directly", color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle("The agents use almost none of a signal that is really there", x=0.012, ha="left", color=INK, fontsize=13.5, fontweight="bold")
    fig.text(0.012, 0.905, "Validation years 2016–2022. Large dots: mean of the seven years, three seeds. Small dots: single years.",
             color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--needed", type=float, default=10.0)
    args = parser.parse_args()
    table = shares(args.run_dir)
    print(table.assign(mean=table.mean(axis=1)).round(1).to_string())
    plot(table, args.needed, args.output)


if __name__ == "__main__":
    main()
