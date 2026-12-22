"""The decision-step arms are the fully invested arm with decision steps and at most one more change."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
STEPS = {"pit_full_steps_20k": 20000, "pit_full_steps": 100000, "pit_full_steps_lownoise": 100000,
         "pit_full_steps_monthly_20k": 20000}


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / name).read_text())


def _strip(variant: dict) -> dict:
    return {k: x for k, x in copy.deepcopy(variant).items() if k not in {"name", "description"}}


def test_the_arms_change_only_what_they_say():
    base, spec = _load("pit_relative_reward_cashcap.yaml"), _load("pit_decision_steps_full.yaml")
    for key in ("data", "splits", "universe", "features", "base", "seeds"):
        assert spec[key] == base[key], key
    full = _strip(next(v for v in base["variants"] if v["name"] == "pit_cashcap_full"))
    arms = {v["name"]: _strip(v) for v in spec["variants"]}
    assert list(arms) == list(STEPS)
    for name, arm in arms.items():
        assert arm["training"].pop("decision_steps") is True
        assert arm["training"].pop("total_timesteps") == STEPS[name]
        if name == "pit_full_steps_lownoise":
            assert arm["training"]["policy"].pop("log_std_init") == -1.0
        if name == "pit_full_steps_monthly_20k":
            assert arm["environment"].pop("rebalance_every") == 21
        assert arm == full, name


def test_the_task_list_covers_every_model_once_with_the_configured_steps():
    lines = [x.split() for x in (ROOT / "slurm/pools/bistka_20261222.tasks").read_text().splitlines()
             if x.strip() and not x.startswith("#")]
    assert len(lines) == 140 == len({tuple(x) for x in lines})
    assert {(x[5], int(x[4]), int(x[6])) for x in lines} == {
        (v, y, s) for v in STEPS for y in range(2016, 2023) for s in range(42, 47)}
    assert all(int(x[3]) == STEPS[x[5]] and x[2] == "config/pit_decision_steps_full.yaml" for x in lines)


def test_the_starting_noise_reaches_the_policy():
    import gymnasium as gym
    import numpy as np

    from src.models.shared_asset_policy import policy_from_config

    spec = _load("pit_decision_steps_full.yaml")
    columns = spec["features"]["stock_columns"] + spec["features"]["market_columns"] + ["slot_valid"]
    stats = {c: (0.0, 1.0) for c in columns}
    lookback, assets = 4, 6
    space = gym.spaces.Box(-np.inf, np.inf, (lookback * assets * len(columns) + assets + 1,), np.float32)
    for name, expected in (("pit_full_steps", 1.0), ("pit_full_steps_lownoise", math.exp(-1.0))):
        variant = next(v for v in spec["variants"] if v["name"] == name)
        config = {**spec["base"]["training"]["policy"], **variant["training"]["policy"]}
        cls, kwargs = policy_from_config(config, lookback=lookback, num_assets=assets, feature_columns=columns,
                                         feature_stats=stats)
        policy = cls(space, gym.spaces.Box(-5.0, 5.0, (assets + 1,), np.float32), lambda _: 3e-4, **kwargs)
        assert policy.log_std.exp().detach().numpy() == pytest.approx(expected)
    with pytest.raises(ValueError, match="log_std_init"):
        policy_from_config({"log_std_init": -1.0}, lookback=lookback, num_assets=assets, feature_columns=columns)
