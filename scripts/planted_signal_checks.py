"""Does the agent use a planted signal, and what was that signal worth? (milestone M6; no model, no training)

Reads the planted-signal arms of ``config/pit_planted_signal.yaml`` after they are trained:

- **Yardstick:** ``planted_rule_<strength>_<schedule>`` trades the signal directly, with weights proportional to
  ``exp(signal)`` over the tradable members. That is a policy the agent can represent exactly (each stock's score is its
  own signal). Same schedule, 0.5-point band, costs and accounting as the agents' ensembles.
- **Signal tilt:** on every decision, the weighted mean of the signal's last visible value over the stocks held, minus
  its plain mean over them. It is 0 for equal weight or a policy that ignores the signal, about 1 for the yardstick, and
  far less noisy than returns. The rank correlation between weights and signal is reported too, but it ignores size: a
  negligible tilt can have a high one.
- **Verdict** (fixed in ``docs/planted_signal_plan_20261223.md`` before any run): an arm uses its signal if its
  seed-mean tilt is above zero in every validation year, its average is above the largest yearly tilt, in size, of the
  arm trained on pure noise, and it is at least 10% of the yardstick's tilt on the same signal and schedule.

The planted signal contains future returns, so no return here is an achievable performance.

    python -m scripts.planted_signal_checks --config config/pit_planted_signal.yaml --source-run results/<run> \\
        --ensembles results/<ensemble> ... --rules-dir results/<rules> --output-dir results/<out>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.run_pit_walk_forward import _deep_merge, baseline_curves, load_inputs, make_env, rollout, window
from src.features.planted_signal import future_returns, signal_column

PREFIX = "planted_signal_"
MIN_SHARE = 0.10  # of the yardstick's tilt


def arm_settings(spec: dict) -> dict[str, dict]:
    """Each variant's signal column and decision schedule."""
    out = {}
    for variant in spec["variants"]:
        columns = [c for c in variant["features"]["stock_columns"] if c.startswith(PREFIX)]
        if len(columns) != 1:
            raise ValueError(f"{variant['name']} must read exactly one planted signal, found {columns}")
        every = int(variant.get("environment", {}).get("rebalance_every", spec["base"]["environment"]["rebalance_every"]))
        out[variant["name"]] = {"column": columns[0], "every": every}
    return out


def rule_name(column: str, every: int) -> str:
    return f"planted_rule_{column.removeprefix(PREFIX)}_{'monthly' if every == 21 else f'every{every}'}"


def signal_rule(column: str):
    """Slot weights proportional to exp(signal), from the last session the decision can see."""
    def policy(obs, env, step):
        slots = env.slots[env.current_step]
        valid = slots >= 0
        scores = env.stock_tensor[env.current_step - 1, slots[valid], env.stock_feature_columns.index(column)]
        weights = np.zeros(env.num_slots)
        if valid.any():
            raw = np.exp(scores - scores.max())
            weights[valid] = raw / raw.sum()
        return weights
    return policy


def signal_use(holdings: pd.DataFrame, curve: pd.DataFrame, signal: pd.DataFrame, future: pd.DataFrame,
               every: int) -> dict[str, float]:
    """Mean tilt and rank correlations on the decisions; ``signal`` and ``future`` are session x series tables.

    Row ``k >= 1`` of a curve is the session after decision ``k - 1``, and its holdings are the targets after one
    session of drift. The decision's last input row is the session before the decision.
    """
    dates = list(pd.to_datetime(curve["date"]))
    weights = {pd.Timestamp(d): g.set_index("ticker")["weight"] for d, g in holdings.groupby("date")}
    rows = []
    for k in range(1, len(dates), every):
        held = weights.get(dates[k])
        seen = signal.index.get_loc(dates[k - 1]) - 1
        if held is None or len(held) < 3 or seen < 0:
            continue
        table = pd.DataFrame({"weight": held, "signal": signal.iloc[seen].reindex(held.index),
                              "future": future.iloc[seen].reindex(held.index)})
        rho = table.rank().corr()
        tilt = float(np.average(table["signal"], weights=table["weight"]) - table["signal"].mean())
        rows.append({"signal_tilt": tilt, "signal_use": rho.loc["weight", "signal"], "weight_ic": rho.loc["weight", "future"],
                     "signal_ic": rho.loc["signal", "future"]})
    if not rows:
        return {}
    return {**pd.DataFrame(rows).fillna(0.0).mean().to_dict(), "decisions": len(rows)}


def verdicts(use: pd.DataFrame, noise_variant: str, yardstick: dict[str, float]) -> pd.DataFrame:
    """The fixed rule on the single models' seed means; ``yardstick`` is each variant's rule tilt (module docstring)."""
    by_year = use.groupby(["variant", "fold"])["signal_tilt"].mean().unstack()
    ceiling = float(by_year.loc[noise_variant].abs().max())
    out = pd.DataFrame({"mean_tilt": by_year.mean(axis=1), "lowest_year": by_year.min(axis=1),
                        "years_above_zero": (by_year > 0).sum(axis=1), "years": by_year.notna().sum(axis=1)})
    out["noise_ceiling"] = ceiling
    out["share_of_yardstick"] = out["mean_tilt"] / pd.Series(yardstick).reindex(out.index)
    out["uses_signal"] = ((out["years_above_zero"] == out["years"]) & (out["mean_tilt"] > ceiling)
                          & (out["share_of_yardstick"] >= MIN_SHARE))
    out.loc[noise_variant, "uses_signal"] = False
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--ensembles", nargs="*", default=[], help="ensemble run folders, one per arm")
    parser.add_argument("--rules-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--noise-variant", default="planted_000")
    parser.add_argument("--band", type=float, default=0.005)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.config).read_text())
    limit = pd.Timestamp(spec["splits"]["validation_end"])
    arms = arm_settings(spec)
    lookback = int(spec["features"]["lookback"])
    base = _deep_merge({"features": spec["features"], "universe": spec["universe"]}, spec["base"])
    mask, panel, _ = load_inputs(spec, Path(args.root))
    if panel["date"].max() > limit:
        raise AssertionError("the planted panel reaches past the validation end")
    closes = panel.pivot(index="date", columns="ticker", values="close").sort_index()
    future = future_returns(closes, int(spec["data"]["planted_signal"]["horizon"]))
    signals = {a["column"]: panel.pivot(index="date", columns="ticker", values=a["column"]).sort_index() for a in arms.values()}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(args.source_run)
    rows = []

    def add(policy: str, variant: str, kind: str, seed, year: int, folder: Path, column: str, every: int) -> None:
        stats = signal_use(pd.read_csv(folder / "validation_holdings.csv"), pd.read_csv(folder / "validation_equity_curve.csv"),
                           signals[column], future, every)
        rows.append({"fold": year, "policy": policy, "variant": variant, "kind": kind, "seed": seed, **stats})

    years = sorted(int(p.name.split("_")[1]) for p in source.glob("fold_*") if p.is_dir())
    for year in years:
        val = window(panel, f"{year}-01-01", min(pd.Timestamp(f"{year}-12-31"), limit).date().isoformat(), lookback)
        curves = baseline_curves(base, val, mask)
        for column, every in sorted({(a["column"], a["every"]) for a in arms.values()}):
            config = _deep_merge(base, {"environment": {"no_trade_band": args.band, "max_cash_weight": 0.0},
                                        "universe": {"slot_order": "sticky"},
                                        "features": {"stock_columns": [*spec["features"]["stock_columns"], column]}})
            name = rule_name(column, every)
            curve, holdings = rollout(make_env(config, val, mask, training=False, rebalance_every=every), signal_rule(column), name)
            folder = Path(args.rules_dir) / f"fold_{year}" / "planted_rules" / "runs" / name
            folder.mkdir(parents=True, exist_ok=True)
            curve.to_csv(folder / "validation_equity_curve.csv", index=False)
            holdings.to_csv(folder / "validation_holdings.csv", index=False)
            curves.append(curve)
            add(name, name, "rule", "", year, folder, column, every)
        pd.concat(curves, ignore_index=True).to_csv(
            Path(args.rules_dir) / f"fold_{year}" / "planted_rules" / "validation_equity_curves.csv", index=False)
        for variant, arm in arms.items():
            for folder in sorted((source / f"fold_{year}").glob(f"{variant}_seed*/runs/{variant}_seed*")):
                add(folder.name, variant, "single", int(folder.name.rsplit("_seed", 1)[1]), year, folder, arm["column"], arm["every"])
            for run in args.ensembles:
                folder = Path(run) / f"fold_{year}" / "ensemble_band" / "runs" / f"{variant}_ensemble_band"
                if folder.is_dir():
                    add(folder.name, folder.name, "ensemble", "", year, folder, arm["column"], arm["every"])
    use = pd.DataFrame(rows)
    use.to_csv(out / "planted_signal_use.csv", index=False)
    summary = use.groupby(["kind", "variant"])[["signal_tilt", "signal_use", "weight_ic", "signal_ic"]].mean()
    summary.to_csv(out / "planted_signal_use_summary.csv")
    print(summary.round(3).to_string())
    singles = use[use["kind"] == "single"]
    if args.noise_variant in set(singles["variant"]):
        rules = summary.loc["rule", "signal_tilt"]
        yardstick = {v: float(rules[rule_name(a["column"], a["every"])]) for v, a in arms.items()}
        result = verdicts(singles, args.noise_variant, yardstick)
        result.to_csv(out / "planted_signal_verdicts.csv")
        print(result.round(3).to_string())
    print(json.dumps({"years": years, "rows": len(use), "signal": spec["data"]["planted_signal"]}))


if __name__ == "__main__":
    main()
