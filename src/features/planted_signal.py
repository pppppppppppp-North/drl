"""A planted signal of known strength: a test of the agent, never a trading input (milestone M6).

The learned designs end up close to equal weight. Either the real inputs hold nothing the agent could use, or the
agent cannot learn a signal of realistic strength. A signal whose strength is known separates the two: the same
agent is trained with one extra stock input that does predict returns, by a chosen amount.

**The signal contains future returns by construction.** A policy that reads it has no achievable performance, so its
returns say only how much of a known signal the agent finds. They are not results of a design, are not compared with
the designs' results and are not candidates for selection.

For horizon ``H`` and strength ``c``, on every session ``d``:

- the future part is the log return from the close of ``d + 1`` to the close of ``d + 1 + H``. A decision at session
  ``t`` reads inputs up to ``t - 1`` and trades at the close of ``t``, so the row it reads last describes exactly the
  ``H`` sessions after its trade. It is turned into normal scores of its rank across the series priced that session;
- the noise part is standard normal, independent across series, and a moving average over ``H`` sessions, so it is as
  persistent as the overlapping future returns and the signal cannot be told apart by how fast it changes;
- the signal is ``c * future + sqrt(1 - c ** 2) * noise``, so its correlation with the future scores is ``c``.

All strengths share one noise draw, so they differ in strength only. Sessions after ``end`` are dropped before any
future return is computed: no price after ``end`` can enter. The last ``H`` sessions before it use the shorter return
that is left, and a series with no later price that session gets the middle score, 0.
"""
from __future__ import annotations

from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd


def signal_column(strength: float) -> str:
    """``planted_signal_005`` for a strength of 0.05."""
    if not 0.0 <= float(strength) < 1.0:
        raise ValueError(f"a planted signal's strength must be in [0, 1), got {strength!r}")
    return f"planted_signal_{round(float(strength) * 100):03d}"


def future_returns(closes: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Log return from the next session's close over ``horizon`` sessions, or over what is left at the end.

    ``closes`` has one row per session and one column per series. A gap keeps the last close.
    """
    if int(horizon) < 1:
        raise ValueError(f"horizon must be positive, got {horizon!r}")
    logs = np.log(closes.ffill())
    later = logs.shift(-(1 + int(horizon))).fillna(logs.iloc[-1])  # past the end: the last close
    start = logs.shift(-1)
    out = later - start
    return out.where(closes.notna() & start.notna())


def normal_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Normal scores of each row's ranks; ties share their mean rank and missing values stay missing."""
    share = (frame.rank(axis=1, method="average") - 0.5).div(frame.notna().sum(axis=1), axis=0)
    inverse = np.vectorize(NormalDist().inv_cdf, otypes=[float])
    values = share.to_numpy()
    out = np.full(values.shape, np.nan)
    known = np.isfinite(values)
    out[known] = inverse(values[known])
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def add_planted_signals(panel: pd.DataFrame, strengths: Sequence[float], *, end: str | pd.Timestamp,
                        horizon: int = 21, seed: int = 20261223) -> pd.DataFrame:
    """``panel`` up to ``end`` with one ``signal_column`` per strength (see the module docstring)."""
    strengths = [float(c) for c in strengths]
    names = [signal_column(c) for c in strengths]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"the planted strengths must be distinct at two decimals, got {strengths}")
    dates = pd.to_datetime(panel["date"])
    kept = panel[dates <= pd.Timestamp(end)].reset_index(drop=True)
    if kept.empty:
        raise ValueError(f"the panel has no session up to {end}")
    kept_dates = pd.to_datetime(kept["date"])
    closes = kept.assign(date=kept_dates).pivot(index="date", columns="ticker", values="close").sort_index()
    future = normal_scores(future_returns(closes, horizon)).fillna(0.0).to_numpy()
    draws = np.random.default_rng(int(seed)).standard_normal((len(closes) + int(horizon) - 1, closes.shape[1]))
    total = np.vstack([np.zeros((1, closes.shape[1])), np.cumsum(draws, axis=0)])
    noise = (total[int(horizon):] - total[: -int(horizon)]) / np.sqrt(int(horizon))
    rows = closes.index.get_indexer(kept_dates)
    columns = closes.columns.get_indexer(kept["ticker"])
    for c, name in zip(strengths, names):
        kept[name] = (c * future + np.sqrt(1.0 - c * c) * noise)[rows, columns]
    return kept
