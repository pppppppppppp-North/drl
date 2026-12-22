"""Equal weight traded on the agent's own schedule: controls for the point-in-time designs (milestone M6).

The equal-weight benchmark rebalances every 21 sessions without a no-trade band. The learned designs decide
every five sessions, and their ensembles trade with a 0.5-point band. An ensemble can therefore differ from the
benchmark through its schedule alone. These controls hold the same constant equal-weight target as the benchmark
on the agent's schedule, so what is left between a design and its control comes from the policy:

- ``pit_equal_weight_weekly``: every five sessions, no band (the schedule of a single model);
- ``pit_equal_weight_weekly_band``: every five sessions with the band (the schedule of an ensemble + band);
- ``pit_equal_weight_monthly_band``: every 21 sessions with the band (an ensemble + band that decides monthly).

Same sessions, members, costs and accounting as ``scripts.run_pit_walk_forward``; no model, no parameters, no
training. Prices after ``splits.validation_end`` are dropped as soon as they are loaded, so the test years and the
sealed holdouts are never used. Output: ``<run-dir>/fold_<Y>/schedule_controls/validation_equity_curves.csv``.

    python -m scripts.pit_schedule_controls --config config/pit_relative_reward_cashcap.yaml \\
        --run-dir results/pit_schedule_controls --years 2016 2017 2018 2019 2020 2021 2022
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from scripts.run_pit_walk_forward import (_deep_merge, baseline_curves, equal_weight_policy, load_inputs, make_env,
                                          rollout, window)

WEEKLY = "pit_equal_weight_weekly"
WEEKLY_BAND = "pit_equal_weight_weekly_band"
MONTHLY_BAND = "pit_equal_weight_monthly_band"


def control_curves(base: dict, val: pd.DataFrame, mask: pd.DataFrame, band: float) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """(name, curve, holdings) of each control; the weekly ones use the config's own decision schedule."""
    out = []
    for name, width, every in ((WEEKLY, 0.0, None), (WEEKLY_BAND, float(band), None), (MONTHLY_BAND, float(band), 21)):
        config = _deep_merge(base, {"environment": {"no_trade_band": width}, "universe": {"slot_order": "sticky"}})
        env = make_env(config, val, mask, training=False, rebalance_every=every)
        curve, holdings = rollout(env, equal_weight_policy, name)
        out.append((name, curve, holdings))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--years", nargs="+", type=int, required=True)
    parser.add_argument("--band", type=float, default=0.005)
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.config).read_text())
    limit = pd.Timestamp(spec["splits"]["validation_end"])
    if any(pd.Timestamp(f"{y}-01-01") > limit for y in args.years):
        raise SystemExit(f"a year starts after the configured validation end {limit.date()}")
    base = _deep_merge({"features": spec["features"], "universe": spec["universe"]}, spec["base"])
    mask, panel, _ = load_inputs(spec, Path(args.root))
    panel = panel[panel["date"] <= limit].reset_index(drop=True)
    for year in args.years:
        end = min(pd.Timestamp(f"{year}-12-31"), limit).date().isoformat()
        val = window(panel, f"{year}-01-01", end, int(spec["features"]["lookback"]))
        controls = control_curves(base, val, mask, args.band)
        out = Path(args.run_dir) / f"fold_{year}" / "schedule_controls"
        out.mkdir(parents=True, exist_ok=True)
        frame = pd.concat([*baseline_curves(base, val, mask), *(c for _, c, _ in controls)], ignore_index=True)
        frame.to_csv(out / "validation_equity_curves.csv", index=False)
        pd.concat([h for _, _, h in controls], ignore_index=True).to_csv(out / "validation_holdings.csv", index=False)
        finals = frame.groupby("policy")["portfolio_value"].agg(lambda s: s.iloc[-1] / s.iloc[0] - 1)
        print(year, {k: round(v, 4) for k, v in finals.items()}, flush=True)


if __name__ == "__main__":
    main()
