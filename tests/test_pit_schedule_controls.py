"""The schedule controls hold equal weight on the agent's schedule and differ from it only in the trades."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.pit_schedule_controls import MONTHLY_BAND, WEEKLY, WEEKLY_BAND, control_curves
from tests.test_point_in_time_env import _env, _membership, _panel

ALL = {"A.BK": (0, 80), "B.BK": (0, 80), "C.BK": (0, 80)}


def _controls(band: float):
    panel = _panel()
    membership = _membership(panel, ALL)
    env = _env(panel, membership)
    base = {
        "features": {"stock_columns": env.stock_feature_columns, "market_columns": env.market_feature_columns,
                     "lookback": env.lookback},
        "universe": {"num_slots": env.num_slots, "min_history_sessions": env.min_history_sessions},
        "environment": {"initial_cash": 1e6, "transaction_cost": 0.0015, "slippage": 0.0005, "rebalance_every": 5},
    }
    return {name: (curve, holdings) for name, curve, holdings in control_curves(base, panel, membership, band)}


def test_the_weekly_control_returns_to_equal_weight_every_five_sessions() -> None:
    curve, holdings = _controls(0.005)[WEEKLY]
    traded = np.flatnonzero(curve["turnover"].to_numpy()[1:] > 1e-12)
    assert len(traded) > 2 and set(traded % 5) == {0}
    assert curve["turnover"].iloc[1] == pytest.approx(1.0)  # fully invested from the first decision
    assert set(holdings["ticker"]) == set(ALL)


def test_the_monthly_control_trades_on_the_benchmark_schedule_only() -> None:
    turnover = _controls(0.0)[MONTHLY_BAND][0]["turnover"].to_numpy()[1:]
    traded = np.flatnonzero(turnover > 1e-12)
    assert len(traded) > 1 and set(traded % 21) == {0}


def test_the_band_only_removes_small_trades() -> None:
    wide = _controls(0.9)
    assert wide[WEEKLY_BAND][0]["turnover"].iloc[2:].sum() == 0.0  # nothing drifts that far, so it never trades again
    none = _controls(0.0)
    assert np.allclose(none[WEEKLY][0]["portfolio_value"], none[WEEKLY_BAND][0]["portfolio_value"])
    some = _controls(0.005)
    assert some[WEEKLY_BAND][0]["turnover"].sum() <= some[WEEKLY][0]["turnover"].sum()
