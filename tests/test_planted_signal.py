"""The planted signal has the stated strength and timing, and nothing after its end date enters."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.plot_planted_signal import ARMS, shares
from scripts.planted_signal_checks import rule_name, signal_rule, signal_use, verdicts
from scripts.run_pit_walk_forward import rollout
from src.envs.point_in_time_env import PointInTimeSlotEnv
from src.features.planted_signal import add_planted_signals, future_returns, normal_scores, signal_column
from tests.test_point_in_time_env import MARKET, STOCK, _membership, _panel

TICKERS = tuple(f"S{i:02d}.BK" for i in range(30))


def _planted(strengths, n_dates=400, **kwargs):
    panel = _panel(n_dates=n_dates, tickers=TICKERS)
    end = kwargs.pop("end", panel["date"].max())
    return panel, add_planted_signals(panel, strengths, end=end, **kwargs)


def test_the_future_return_starts_after_the_session_a_decision_trades_on() -> None:
    closes = pd.DataFrame({"A": np.exp(np.arange(10) ** 2 / 100.0)})
    out = future_returns(closes, 3)["A"].to_numpy()
    logs = np.arange(10) ** 2 / 100.0
    assert out[2] == pytest.approx(logs[6] - logs[3])  # row 2 is read at session 3, which trades at close 3
    assert out[7] == pytest.approx(logs[9] - logs[8])  # shorter at the end
    assert np.isnan(out[9])


@pytest.mark.parametrize("strength", [0.0, 0.2, 0.6])
def test_the_strength_is_the_correlation_with_the_future_scores(strength) -> None:
    _, planted = _planted([strength], n_dates=1500)
    closes = planted.pivot(index="date", columns="ticker", values="close")
    scores = normal_scores(future_returns(closes, 21)).iloc[:-30]
    signal = planted.pivot(index="date", columns="ticker", values=signal_column(strength)).iloc[:-30]
    rho = np.corrcoef(scores.to_numpy().ravel(), signal.to_numpy().ravel())[0, 1]
    assert rho == pytest.approx(strength, abs=0.05)
    assert signal.to_numpy().std() == pytest.approx(1.0, abs=0.07)


def test_no_price_after_the_end_enters() -> None:
    panel = _panel(n_dates=200, tickers=TICKERS)
    end = sorted(panel["date"].unique())[149]
    changed = panel.copy()
    changed.loc[changed["date"] > end, "close"] *= 7.0
    a, b = (add_planted_signals(p, [0.4], end=end) for p in (panel, changed))
    pd.testing.assert_frame_equal(a, b)
    assert a["date"].max() == end
    assert np.isfinite(a[signal_column(0.4)]).all()
    pd.testing.assert_frame_equal(a[panel.columns], panel[panel["date"] <= end].reset_index(drop=True))


def test_strengths_share_their_noise_and_bad_ones_are_refused() -> None:
    _, both = _planted([0.0, 0.4])
    _, alone = _planted([0.4])
    assert np.allclose(both["planted_signal_040"], alone["planted_signal_040"])
    for bad in ([], [0.1, 0.101], [1.0], [-0.1]):
        with pytest.raises(ValueError):
            _planted(bad)


def _run(planted, column, policy, every=21):
    membership = _membership(planted, {t: (0, planted["date"].nunique()) for t in TICKERS})
    env = PointInTimeSlotEnv(planted, membership, [*STOCK, column], MARKET, num_slots=30, lookback=5, min_history_sessions=1,
                             rebalance_every=every, slot_order="sticky", max_cash_weight=0.0)
    return rollout(env, policy, "p")


def test_the_rule_reads_the_signal_the_agent_sees_and_profits_from_a_strong_one() -> None:
    _, planted = _planted([0.0, 0.8])
    closes = planted.pivot(index="date", columns="ticker", values="close")
    future = future_returns(closes, 21)
    results = {}
    for column in ("planted_signal_000", "planted_signal_080"):
        curve, holdings = _run(planted, column, signal_rule(column))
        signal = planted.pivot(index="date", columns="ticker", values=column)
        results[column] = (curve["portfolio_value"].iloc[-1], signal_use(holdings, curve, signal, future, 21))
    even, holdings = _run(planted, "planted_signal_080", lambda obs, env, step: np.full(30, 1 / 30))
    assert results["planted_signal_080"][0] > 1.3 * even["portfolio_value"].iloc[-1]
    assert results["planted_signal_080"][1]["signal_use"] > 0.98
    assert 0.8 < results["planted_signal_080"][1]["signal_tilt"] < 1.2
    assert results["planted_signal_080"][1]["weight_ic"] > 0.6
    assert abs(results["planted_signal_000"][1]["weight_ic"]) < 0.2
    signal = planted.pivot(index="date", columns="ticker", values="planted_signal_080")
    assert abs(signal_use(holdings, even, signal, future, 21)["signal_tilt"]) < 0.01
    assert rule_name("planted_signal_005", 21) == "planted_rule_005_monthly"


def test_the_verdict_needs_every_year_more_than_the_noise_arm_and_a_tenth_of_the_rule() -> None:
    values = {"noise": [0.05, -0.08, 0.01], "clear": [0.2, 0.3, 0.1], "one_bad_year": [0.5, 0.5, -0.01],
              "below_noise": [0.05, 0.06, 0.07], "trivial": [0.09, 0.09, 0.09]}
    use = pd.DataFrame([{"variant": v, "fold": 2016 + i, "seed": 42, "signal_tilt": x} for v, xs in values.items() for i, x in enumerate(xs)])
    out = verdicts(use, "noise", {"noise": 1.0, "clear": 1.0, "one_bad_year": 1.0, "below_noise": 0.5, "trivial": 1.0})
    assert out["uses_signal"].to_dict() == {"clear": True, "noise": False, "one_bad_year": False, "below_noise": False, "trivial": False}
    assert out["noise_ceiling"].iloc[0] == pytest.approx(0.08)
    assert out.loc["clear", "share_of_yardstick"] == pytest.approx(0.2)


def test_the_figure_shows_the_share_the_verdict_uses(tmp_path) -> None:
    use = pd.DataFrame([{"kind": "single", "variant": v, "fold": y, "seed": s, "signal_tilt": 0.01 * i + 0.001 * s + (y - 2016) * 0.002}
                        for i, v in enumerate(ARMS) for y in (2016, 2017) for s in (1, 2)])
    use.to_csv(tmp_path / "planted_signal_use.csv", index=False)
    result = verdicts(use, "planted_000", dict.fromkeys(ARMS, 0.9))
    result.to_csv(tmp_path / "planted_signal_verdicts.csv")
    table = shares(tmp_path)
    assert list(table.index) == list(ARMS)
    assert np.allclose(table.mean(axis=1), 100 * result["share_of_yardstick"].loc[list(ARMS)])
