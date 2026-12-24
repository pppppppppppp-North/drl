"""The planted-signal arms are the fully invested design with one planted input and the stated training."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from scripts.planted_signal_checks import arm_settings

ROOT = Path(__file__).resolve().parents[1]
# arm: (signal, decides every, steps, one step per decision)
ARMS = {"planted_000": ("000", 21, 80000, True), "planted_005": ("005", 21, 80000, True),
        "planted_010": ("010", 21, 80000, True), "planted_020": ("020", 21, 80000, True),
        "planted_040_20k": ("040", 21, 20000, True), "planted_020_daily": ("020", 5, 100000, False),
        "planted_020_weekly_20k": ("020", 5, 20000, True)}


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / name).read_text())


def test_the_arms_change_only_what_they_say():
    base, spec = _load("pit_relative_reward_cashcap.yaml"), _load("pit_planted_signal.yaml")
    data = copy.deepcopy(spec["data"])
    assert data.pop("planted_signal") == {"strengths": [0.0, 0.05, 0.1, 0.2, 0.4], "horizon": 21, "seed": 20261223}
    assert data == base["data"]
    for key in ("splits", "universe", "features", "base"):
        assert spec[key] == base[key], key
    assert spec["splits"]["validation_end"] == "2022-12-30" and spec["seeds"] == [42, 43, 44]
    full = next(v for v in base["variants"] if v["name"] == "pit_cashcap_full")
    full = {k: v for k, v in full.items() if k not in {"name", "description"}}
    assert [v["name"] for v in spec["variants"]] == list(ARMS)
    for variant in spec["variants"]:
        signal, every, steps, decisions = ARMS[variant["name"]]
        arm = {k: v for k, v in copy.deepcopy(variant).items() if k not in {"name", "description"}}
        assert arm.pop("features") == {"stock_columns": [*spec["features"]["stock_columns"], f"planted_signal_{signal}"]}
        assert arm["environment"].pop("rebalance_every", 5) == every
        assert arm["training"].pop("total_timesteps") == steps
        assert arm["training"].pop("decision_steps", False) is decisions
        assert arm == full, variant["name"]
    assert arm_settings(spec)["planted_020_daily"] == {"column": "planted_signal_020", "every": 5}


def test_the_task_and_ensemble_lists_cover_every_arm_once():
    def lines(name):
        return [x.split() for x in (ROOT / name).read_text().splitlines() if x.strip() and not x.startswith("#")]
    tasks = lines("slurm/pools/bistka_20261223.tasks")
    assert len(tasks) == 147 == len({tuple(x) for x in tasks})
    assert {(x[5], int(x[4]), int(x[6])) for x in tasks} == {(v, y, s) for v in ARMS for y in range(2016, 2023) for s in (42, 43, 44)}
    assert all(int(x[3]) == ARMS[x[5]][2] and x[2] == "config/pit_planted_signal.yaml" for x in tasks)
    steps = [int(x[3]) for x in tasks]
    assert steps == sorted(steps, reverse=True)  # longest first
    ensembles = lines("slurm/pools/ensembles_20261223.txt")
    assert [x[2] for x in ensembles] == list(ARMS)
    assert {x[1] for x in ensembles} == {x[0] for x in tasks} and len({x[3] for x in ensembles}) == 7


def test_no_design_config_reads_a_planted_signal():
    for path in (ROOT / "config").glob("*.yaml"):
        if path.name != "pit_planted_signal.yaml":
            assert "planted_signal" not in path.read_text(), path.name
