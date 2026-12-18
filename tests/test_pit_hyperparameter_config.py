"""The hyperparameter arms change one training setting of the locked point-in-time design each."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

CHANGES = {
    "pit_cashcap_hp_locked": {},
    "pit_cashcap_hp_a2c": {"algo": "a2c"},
    "pit_cashcap_hp_lr1e4": {"learning_rate": 0.0001},
    "pit_cashcap_hp_lr1e3": {"learning_rate": 0.001},
    "pit_cashcap_hp_ent001": {"ent_coef": 0.01},
    "pit_cashcap_hp_gamma0999": {"gamma": 0.999},
    "pit_cashcap_hp_gae099": {"gae_lambda": 0.99},
    "pit_cashcap_hp_nsteps512": {"n_steps": 512},
}


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / name).read_text())


def _strip(variant: dict) -> dict:
    return {k: x for k, x in variant.items() if k not in {"name", "description"}}


def test_each_arm_is_the_locked_variant_with_one_training_setting_changed():
    base, spec = _load("pit_walk_forward_experiment.yaml"), _load("pit_hyperparameter_cashcap.yaml")
    for key in ("data", "splits", "universe", "features", "base"):
        assert spec[key] == base[key], key
    assert spec["seeds"] == [42, 43, 44, 45, 46]
    assert [v["name"] for v in spec["variants"]] == list(CHANGES)
    locked = next(v for v in base["variants"] if v["name"] == "pit_plan_weekly_lstm_shared_cashcap")
    for variant in spec["variants"]:
        arm = copy.deepcopy(variant)
        change = CHANGES[arm["name"]]
        for key, value in change.items():
            assert arm["training"].pop(key) == value, (arm["name"], key)
            # The locked variant does not set it, and the arm's value differs from the base's (gamma and algo are
            # set in the base; the others are the algorithm's defaults there).
            assert key not in locked["training"], key
            assert base["base"]["training"].get(key) != value, key
        assert _strip(arm) == _strip(locked), arm["name"]


def test_the_changed_settings_reach_the_algorithm():
    from src.train import _algorithm_kwargs

    spec = _load("pit_hyperparameter_cashcap.yaml")
    for variant in spec["variants"]:
        training = {**spec["base"]["training"], **variant["training"]}
        kwargs = _algorithm_kwargs(training["algo"], int(training["total_timesteps"]), training)
        for key, value in CHANGES[variant["name"]].items():
            if key != "algo":
                assert kwargs[key] == value, (variant["name"], key)
