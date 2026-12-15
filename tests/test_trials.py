"""Trial record, output validation and training data."""

from __future__ import annotations

import json
import math

import pytest
import torch

from bo_engine.config import load_config
from bo_engine.dataset import training_set
from bo_engine.proposal import propose
from bo_engine.space import in_box
from bo_engine.trials import INITIAL, TrialLog, make_record

from model_helpers import models_from_records, records_for, toy_outputs, unit_points


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)  # cost (log), quality soft >= 40, load hard <= 100


SETTING = {"x1": 0.5, "x2": 0.5, "x3": 0.5}


def test_record_flags_and_measured_margins(cfg):
    rec, warnings = make_record(cfg, 3, SETTING, {"cost": 2.0, "quality": 36.0, "load": 101.5}, INITIAL)
    assert warnings == []
    assert rec.trial == 3 and rec.mode == INITIAL and rec.setting == SETTING
    assert rec.flags == {"violated_hard": ["load"], "violated_soft": ["quality"], "not_measured": []}
    assert rec.measured_margin == {"load": pytest.approx(-1.5)}  # limit − y for '<='
    # a missing reading is listed as not measured, not as violated
    rec2, _ = make_record(cfg, 4, SETTING, {"cost": 2.0, "quality": None, "load": None}, INITIAL)
    assert rec2.flags == {"violated_hard": [], "violated_soft": [], "not_measured": ["quality", "load"]}
    assert rec2.measured_margin == {"load": None}


@pytest.mark.parametrize(
    "value, reason",
    [
        (-1.0, "must be > 0 because the output is log-transformed"),
        (0.0, "must be > 0 because the output is log-transformed"),
        (math.nan, "must be a finite number"),
        (math.inf, "must be a finite number"),
        ("2.0", "must be a finite number"),
        (True, "must be a finite number"),
    ],
)
def test_i_invalid_value_is_rejected_and_recorded_missing(cfg, value, reason):
    rec, warnings = make_record(cfg, 5, SETTING, {"cost": value, "quality": 42.0, "load": 70.0}, INITIAL)
    assert rec.outputs == {"cost": None, "quality": 42.0, "load": 70.0}
    assert len(warnings) == 1
    assert warnings[0].startswith(f"Trial 5: cost value {value!r} rejected (") and reason in warnings[0]
    assert warnings[0].endswith("recorded as missing.") and "spec" not in warnings[0]


def test_missing_and_unknown_output_keys(cfg):
    rec, warnings = make_record(cfg, 2, SETTING, {"cost": 2.0, "load": 70.0, "colour": 3.0}, INITIAL)
    assert rec.outputs["quality"] is None  # absent key: missing reading
    assert warnings == ["Trial 2: unknown output(s) ignored: colour."]


def test_i_missing_value_is_skipped_by_that_gp_only_and_the_run_continues(cfg):
    X = unit_points(7, cfg.d, seed=3, spread=0.1)
    outs = toy_outputs(X)
    outs[2]["quality"] = None  # trial 3: one output missing
    outs[4]["cost"] = -0.3  # trial 5: a value ≤ 0 for the log-transformed objective
    records = records_for(cfg, X, outs)
    assert records[4].outputs["cost"] is None  # rejected, recorded as missing

    ids = {name: training_set(cfg, records, name).ids for name in cfg.output_names}
    assert ids == {"cost": (1, 2, 3, 4, 6, 7), "quality": (1, 2, 4, 5, 6, 7), "load": (1, 2, 3, 4, 5, 6, 7)}
    ts = training_set(cfg, records, "cost")
    assert torch.allclose(ts.y.squeeze(-1), torch.tensor([math.log(o["cost"]) for i, o in enumerate(outs) if i != 4]))

    # the run continues: every GP fits and the next BO proposal is made
    models = models_from_records(cfg, records)
    p = propose(cfg, models, records, trial=8)
    assert in_box(p.setting, cfg.search_box) and p.log["cautious_margin"]["load"] >= 0


def test_training_set_uses_the_trial_settings_in_normalised_units(make_config):
    cfg = load_config(make_config())  # a ∈ [0, 10], b ∈ [−1, 1]
    rec, _ = make_record(cfg, 1, {"a": 2.5, "b": 0.5}, {"f": 2.0, "s": 11.0, "h": 40.0}, INITIAL)
    ts = training_set(cfg, [rec], "h")
    assert ts.X.tolist() == [[0.25, 0.75]] and ts.ids == (1,)
    assert training_set(cfg, [], "h").n == 0


def test_trial_log_is_json(tmp_path, cfg):
    log = TrialLog()
    rec, _ = make_record(cfg, 1, SETTING, {"cost": 2.0, "quality": 42.0, "load": 70.0}, INITIAL)
    log.trials.append(rec)
    log.warn(1, "A warning.")
    path = tmp_path / "log.json"
    log.write_json(path)
    back = json.loads(path.read_text())
    assert back["trials"][0]["outputs"] == {"cost": 2.0, "quality": 42.0, "load": 70.0}
    assert back["warnings"] == [{"trial": 1, "text": "A warning."}]
    log.after_trial.append({"value": math.nan})
    with pytest.raises(ValueError):
        log.write_json(path)  # non-finite numbers are refused, not written
