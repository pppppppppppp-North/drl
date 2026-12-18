"""The relative-reward and fully invested arms change only the reward benchmark and the cash cap."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from src.envs.long_term_env import LongTermRewardConfig

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / name).read_text())


def _strip(variant: dict) -> dict:
    return {k: x for k, x in variant.items() if k not in {"name", "description"}}


def test_the_arms_are_the_locked_design_with_one_or_two_changes():
    base, spec = _load("pit_walk_forward_experiment.yaml"), _load("pit_relative_reward_cashcap.yaml")
    for key in ("data", "splits", "universe", "features", "base"):
        assert spec[key] == base[key], key
    assert spec["splits"]["validation_end"] == "2022-12-30"
    assert spec["seeds"] == [42, 43, 44, 45, 46]
    locked = _strip(next(v for v in base["variants"] if v["name"] == "pit_plan_weekly_lstm_shared_cashcap"))
    assert locked["environment"] == {"max_cash_weight": 0.2}
    arms = {v["name"]: _strip(copy.deepcopy(v)) for v in spec["variants"]}
    assert list(arms) == ["pit_cashcap_rel_ew", "pit_cashcap_full", "pit_cashcap_rel_ew_full"]
    expected = {
        "pit_cashcap_rel_ew": {"max_cash_weight": 0.2, "reward": {"benchmark": "equal_weight"}},
        "pit_cashcap_full": {"max_cash_weight": 0.0},
        "pit_cashcap_rel_ew_full": {"max_cash_weight": 0.0, "reward": {"benchmark": "equal_weight"}},
    }
    for name, arm in arms.items():
        assert arm.pop("environment") == expected[name], name
        assert arm == {k: x for k, x in locked.items() if k != "environment"}, name


def test_the_merged_reward_keeps_the_locked_terms():
    from scripts.run_reward_variant_experiment import _deep_merge

    spec = _load("pit_relative_reward_cashcap.yaml")
    arm = next(v for v in spec["variants"] if v["name"] == "pit_cashcap_rel_ew")
    merged = _deep_merge(spec["base"]["environment"], arm["environment"])
    reward = LongTermRewardConfig(**merged["reward"])
    locked = LongTermRewardConfig(**spec["base"]["environment"]["reward"])
    assert reward.benchmark == "equal_weight" and locked.benchmark == "none"
    assert {**vars(reward), "benchmark": "none"} == vars(locked)
