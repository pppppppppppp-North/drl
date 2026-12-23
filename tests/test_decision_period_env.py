"""One training step per decision period (2026-12-22): the wrapper changes the steps, not the trading."""
from __future__ import annotations

import numpy as np
import pytest

from src.envs.decision_period_env import DecisionPeriodEnv, decision_discount
from src.envs.long_term_env import LongTermRewardConfig
from tests.test_point_in_time_env import _env, _membership, _panel

ALL = {"A.BK": (0, 80), "B.BK": (0, 80), "C.BK": (0, 80)}
REWARD = LongTermRewardConfig(type="plan_main", sharpe_weight=0.1, drawdown_penalty=0.5, drawdown_mode="increment",
                              turnover_penalty=0.0, scale=100.0)


def _pair(k=5, **kwargs):
    panel = _panel()
    membership = _membership(panel, ALL)
    return (_env(panel, membership, reward_config=REWARD, rebalance_every=k, **kwargs),
            _env(panel, membership, reward_config=REWARD, rebalance_every=k, **kwargs))


def _actions(seed=1):
    rng = np.random.default_rng(seed)
    while True:
        yield rng.normal(size=4)


def test_the_daily_env_ignores_actions_between_rebalances() -> None:
    """The reason for the wrapper: four of five sampled actions change nothing in a weekly design."""
    a, b = _pair()
    a.reset(seed=0), b.reset(seed=0)
    first = np.array([2.0, 0.0, -2.0, 0.0])
    a.step(first), b.step(first)
    for _ in range(4):
        obs_a, reward_a, *_ = a.step(np.array([5.0, -5.0, 5.0, -5.0]))
        obs_b, reward_b, *_ = b.step(np.zeros(4))
        assert reward_a == reward_b and np.array_equal(obs_a, obs_b)
    assert a.step(np.array([5.0, -5.0, 5.0, -5.0]))[1] != b.step(np.zeros(4))[1]


@pytest.mark.parametrize("k", [1, 5, 21])
def test_a_wrapped_episode_is_the_same_trading_with_discounted_period_rewards(k) -> None:
    daily, inner = _pair(k)
    gamma = 0.99
    wrapped = DecisionPeriodEnv(inner, gamma=gamma)
    obs_d, _ = daily.reset(seed=0)
    obs_w, _ = wrapped.reset(seed=0)
    actions, done, sessions = _actions(), False, 0
    while not done:
        assert np.array_equal(obs_d, obs_w)  # the policy sees what the daily rollout shows on a rebalance
        action = next(actions)
        obs_w, reward_w, done, _, info_w = wrapped.step(action)
        rewards, turnover = [], 0.0
        for i in range(info_w["period_sessions"]):
            obs_d, reward, done_d, _, info_d = daily.step(action if i == 0 else np.full(4, 99.0))
            rewards.append(reward)
            turnover += info_d["turnover"]
        sessions += len(rewards)
        assert reward_w == pytest.approx(sum(gamma**i * r for i, r in enumerate(rewards)))
        assert info_w["period_turnover"] == pytest.approx(turnover)
        assert info_w["portfolio_value"] == info_d["portfolio_value"]
        assert len(rewards) == k or done
        assert done == done_d
    assert sessions == daily.end_step - daily.start_step


def test_the_discounted_return_of_an_episode_does_not_change() -> None:
    daily, inner = _pair(5)
    gamma, k = 0.99, 5
    wrapped = DecisionPeriodEnv(inner, gamma=gamma)
    daily.reset(seed=0), wrapped.reset(seed=0)
    plan = [a for a, _ in zip(_actions(3), range(40))]
    total_d, t, done = 0.0, 0, False
    while not done:
        _, reward, done, _, _ = daily.step(plan[t // k])
        total_d += gamma**t * reward
        t += 1
    total_w, d, done = 0.0, 0, False
    while not done:
        _, reward, done, _, _ = wrapped.step(plan[d])
        total_w += decision_discount(gamma, k) ** d * reward
        d += 1
    assert total_w == pytest.approx(total_d)
    assert d == -(-t // k)


def test_random_starts_and_short_last_periods_work() -> None:
    env, _ = _pair(5, random_start=True, episode_length=23)
    wrapped = DecisionPeriodEnv(env)
    for seed in range(4):
        wrapped.reset(seed=seed)
        lengths, done = [], False
        while not done:
            _, _, done, _, info = wrapped.step(np.zeros(4))
            lengths.append(info["period_sessions"])
        assert lengths == [5, 5, 5, 5, 3]


def test_bad_settings_and_misaligned_steps_are_rejected() -> None:
    env, _ = _pair(5)
    with pytest.raises(ValueError, match="gamma"):
        DecisionPeriodEnv(env, gamma=0.0)
    with pytest.raises(ValueError, match="rebalance_every"):
        decision_discount(0.99, 0)
    with pytest.raises(TypeError):
        DecisionPeriodEnv(DecisionPeriodEnv(env))
    wrapped = DecisionPeriodEnv(env)
    wrapped.reset(seed=0)
    env.step(np.zeros(4))
    with pytest.raises(RuntimeError, match="rebalancing session"):
        wrapped.step(np.zeros(4))


def _train_with_a_stub(monkeypatch, tmp_path, training: dict) -> dict:
    """Runs the runner's ``train`` with PPO replaced by a stub: it builds everything but trains nothing."""
    import stable_baselines3 as sb3

    from scripts import run_pit_walk_forward as runner

    seen: dict = {}

    class Stub:
        def __init__(self, policy, vec_env, **kwargs):
            seen.update(kwargs=kwargs, env=vec_env.envs[0])
            self.gamma = kwargs["gamma"]

        def learn(self, total_timesteps):
            env = seen["env"]
            env.reset(seed=0)
            seen["infos"] = [env.step(np.zeros(4, dtype=np.float32))[-1] for _ in range(3)]
            seen["timesteps"] = total_timesteps

        def save(self, path):
            pass

    monkeypatch.setattr(sb3, "PPO", Stub)
    panel = _panel()
    first = _env(panel, _membership(panel, ALL))
    config = {
        "features": {"stock_columns": first.stock_feature_columns, "market_columns": first.market_feature_columns,
                     "lookback": first.lookback},
        "universe": {"num_slots": first.num_slots, "min_history_sessions": first.min_history_sessions},
        "environment": {"initial_cash": 1e6, "transaction_cost": 0.0015, "slippage": 0.0005, "rebalance_every": 5},
        "training": {"algo": "ppo", "total_timesteps": 20000, "gamma": 0.99, **training},
    }
    runner.train(config, panel, _membership(panel, ALL), 42, tmp_path)
    return seen


def test_the_runner_trains_on_decisions_only_when_asked(monkeypatch, tmp_path) -> None:
    import json

    daily = _train_with_a_stub(monkeypatch, tmp_path / "daily", {})
    assert daily["kwargs"]["gamma"] == 0.99
    assert "period_sessions" not in daily["infos"][0]
    assert [i["rebalanced"] for i in daily["infos"]] == [True, False, False]

    decisions = _train_with_a_stub(monkeypatch, tmp_path / "decisions", {"decision_steps": True})
    assert decisions["kwargs"]["gamma"] == pytest.approx(0.99**5)
    assert [i["period_sessions"] for i in decisions["infos"]] == [5, 5, 5]
    assert decisions["timesteps"] == 20000
    info = json.loads((tmp_path / "decisions" / "model_info.json").read_text())
    assert info["decision_steps"] is True and info["gamma"] == pytest.approx(0.99**5)
    assert {k: v for k, v in decisions["kwargs"].items() if k != "gamma"} == {
        k: v for k, v in daily["kwargs"].items() if k != "gamma"}
