"""The equal-weight benchmark option of the point-in-time reward (2026-12-18)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.envs.long_term_env import LongTermRewardConfig, LongTermTradingEnv
from tests.test_point_in_time_env import _env, _membership, _panel

ALL = {"A.BK": (0, 80), "B.BK": (0, 80), "C.BK": (0, 80)}


def _reward(**kwargs) -> LongTermRewardConfig:
    options = dict(type="plan_main", sharpe_weight=0.1, drawdown_penalty=0.5, drawdown_mode="increment",
                   turnover_penalty=0.0, scale=100.0)
    options.update(kwargs)
    return LongTermRewardConfig(**options)


def _run(env, action, steps=30):
    env.reset(seed=0)
    out = []
    for _ in range(steps):
        _, reward, done, _, info = env.step(action)
        out.append((reward, info))
        if done:
            break
    return out


def test_the_default_benchmark_leaves_the_reward_unchanged() -> None:
    panel = _panel()
    membership = _membership(panel, ALL)
    before = _run(_env(panel, membership, reward_config=_reward()), np.array([0.3, 0.2, 0.1, 0.0]))
    after = _run(_env(panel, membership, reward_config=_reward(benchmark="none")), np.array([0.3, 0.2, 0.1, 0.0]))
    assert [r for r, _ in before] == [r for r, _ in after]
    assert "benchmark_return" not in before[0][1]


def test_an_equal_weight_agent_without_costs_has_no_relative_return_on_a_rebalance() -> None:
    panel = _panel()
    env = _env(panel, _membership(panel, ALL), transaction_cost=0.0, rebalance_every=1,
               reward_config=_reward(benchmark="equal_weight", sharpe_weight=0.0))
    for reward, info in _run(env, np.array([1 / 3, 1 / 3, 1 / 3]), steps=20):
        assert info["relative_return"] == pytest.approx(0.0, abs=1e-12)
        assert reward == pytest.approx(0.0, abs=1e-9)


def test_the_benchmark_is_the_mean_return_of_the_tradable_members() -> None:
    panel = _panel()
    env = _env(panel, _membership(panel, {"A.BK": (0, 80), "B.BK": (0, 80), "C.BK": (50, 80)}),
               reward_config=_reward(benchmark="equal_weight"))
    env.reset(seed=0)
    step = env.current_step
    _, _, _, _, info = env.step(np.zeros(4))
    tradable = env.tradable[step]
    assert tradable.sum() == 2  # C is not a member yet
    prices = env.close_prices[step : step + 2]
    expected = np.mean(prices[1, tradable] / prices[0, tradable] - 1.0)
    assert info["benchmark_return"] == pytest.approx(expected)
    assert info["relative_return"] == pytest.approx((1 + info["net_return"]) / (1 + expected) - 1)


def test_holding_cash_while_members_rise_is_a_relative_drawdown() -> None:
    panel = _panel()
    panel["close"] = 100.0 * 1.01 ** panel.groupby("ticker").cumcount()  # every member rises 1% a day
    cash = np.array([-5.0, -5.0, -5.0, 5.0])  # almost all cash
    absolute = _run(_env(panel, _membership(panel, ALL), reward_config=_reward()), cash, steps=10)
    relative = _run(_env(panel, _membership(panel, ALL), reward_config=_reward(benchmark="equal_weight")),
                    cash, steps=10)
    assert all(info["drawdown"] == 0.0 for _, info in absolute)  # never below its own peak
    assert all(reward < 0 for reward, _ in relative)  # but always behind equal weight
    assert relative[-1][1]["relative_value"] < relative[0][1]["relative_value"] < 1.0


def test_unknown_benchmarks_and_the_daily_env_are_rejected() -> None:
    with pytest.raises(ValueError, match="benchmark"):
        LongTermRewardConfig(benchmark="etf")
    frame = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=40).repeat(1), "ticker": "A.BK",
                          "close": 100.0, "f": 0.0})
    with pytest.raises(ValueError, match="only supported by PointInTimeSlotEnv"):
        LongTermTradingEnv(frame, ["f"], lookback=5, reward_config=LongTermRewardConfig(benchmark="equal_weight"))
