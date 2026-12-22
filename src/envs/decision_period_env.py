"""One training step per decision (milestone M5), a wrapper around ``PointInTimeSlotEnv``.

``PointInTimeSlotEnv`` steps one session at a time. With ``rebalance_every=k`` it uses the action on every
``k``-th session only and ignores it on the others. An on-policy algorithm trained on those steps still
stores every sampled action and pushes it by its advantage, so ``k - 1`` of every ``k`` samples in the
policy gradient come from actions that did nothing: they add noise and no signal. The observation does not
say which sessions are decisions, so the policy cannot tell them apart either.

``DecisionPeriodEnv`` makes one step cover one decision period: the action is applied on the rebalancing
session, the portfolio is held to the next one, and the reward is the discounted sum of the period's
session rewards (a semi-Markov decision process). With a per-session discount ``gamma``, the discount
between two decisions is ``gamma ** k`` (``decision_discount``), so the objective is the same discounted sum
of session rewards as before.

Training only. The validation, test and holdout rollouts keep stepping one session at a time, and there the
policy's output matters on the same rebalancing sessions with the same observations, so a policy trained
this way is evaluated exactly like every other one (``tests/test_decision_period_env.py``).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from src.envs.point_in_time_env import PointInTimeSlotEnv


def decision_discount(gamma: float, rebalance_every: int) -> float:
    """Discount between two decisions ``rebalance_every`` sessions apart, from a per-session discount."""
    if not 0.0 < float(gamma) <= 1.0:
        raise ValueError(f"gamma must be in (0, 1], got {gamma!r}")
    if int(rebalance_every) < 1:
        raise ValueError(f"rebalance_every must be positive, got {rebalance_every!r}")
    return float(gamma) ** int(rebalance_every)


class DecisionPeriodEnv(gym.Wrapper):
    """Steps a ``PointInTimeSlotEnv`` from one rebalancing session to the next.

    ``gamma`` is the per-session discount used inside a period. The last period of an episode can be
    shorter than ``rebalance_every`` sessions.
    """

    def __init__(self, env: PointInTimeSlotEnv, gamma: float = 1.0) -> None:
        super().__init__(env)
        if not isinstance(env, PointInTimeSlotEnv):
            raise TypeError("DecisionPeriodEnv wraps a PointInTimeSlotEnv")
        decision_discount(gamma, env.rebalance_every)  # validates both
        self.gamma = float(gamma)

    def step(self, action: np.ndarray):
        env = self.env
        if env.steps_since_rebalance % env.rebalance_every != 0:
            raise RuntimeError("the wrapped environment is not on a rebalancing session; step it only through the wrapper")
        total, weight, sessions = 0.0, 1.0, 0
        turnover = 0.0
        while True:
            obs, reward, terminated, truncated, info = env.step(action)
            total += weight * reward
            weight *= self.gamma
            sessions += 1
            turnover += info["turnover"]
            if terminated or truncated or env.steps_since_rebalance % env.rebalance_every == 0:
                break
        return obs, float(total), terminated, truncated, {**info, "period_sessions": sessions, "period_turnover": turnover}
