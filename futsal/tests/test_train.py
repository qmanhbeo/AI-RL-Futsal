from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from futsal_sim.train import append_log_once, atomic_torch_save, train


def make_args(out: Path, *, episodes: int = 1, fresh: bool = True) -> Namespace:
    return Namespace(
        device="cpu",
        seed=19,
        threads=1,
        seconds=0.2,
        out=str(out),
        resume=None,
        fresh=fresh,
        learning_rate=3e-4,
        minutes=0.0,
        episodes=episodes,
        snapshot_every=0,
    )


def test_atomic_checkpoint_replaces_destination_and_leaves_no_temp_file(tmp_path):
    destination = tmp_path / "nested" / "state.pt"
    atomic_torch_save({"episode": 1}, destination)
    atomic_torch_save({"episode": 2}, destination)

    assert torch.load(destination, map_location="cpu", weights_only=False) == {"episode": 2}
    assert list(destination.parent.iterdir()) == [destination]


def test_log_append_is_idempotent_and_repairs_missing_checkpoint_record(tmp_path):
    log_path = tmp_path / "training.jsonl"
    first = {"episode": 1, "score": [0, 0]}
    second = {"episode": 2, "score": [1, 0]}
    append_log_once(log_path, first)
    append_log_once(log_path, first)

    # Simulate a crash that leaves a truncated final JSONL line.
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write('{"episode":')
    append_log_once(log_path, second)
    append_log_once(log_path, second)

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
               if line.strip().startswith("{") and line.rstrip().endswith("}")]
    assert records == [first, second]
    assert log_path.read_text(encoding="utf-8").count('"episode": 1') == 1
    assert log_path.read_text(encoding="utf-8").count('"episode": 2') == 1


def test_fresh_run_refuses_to_overwrite_existing_checkpoint(tmp_path):
    output = tmp_path / "run"
    train(make_args(output))
    checkpoint = output / "training_state.pt"
    original = checkpoint.read_bytes()

    with pytest.raises(FileExistsError, match="choose a new --out directory"):
        train(make_args(output, fresh=True))

    assert checkpoint.read_bytes() == original


def test_explicit_missing_resume_checkpoint_fails(tmp_path):
    args = make_args(tmp_path / "run", fresh=False)
    args.resume = str(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError, match="requested resume checkpoint does not exist"):
        train(args)


def test_split_resume_matches_uninterrupted_training(tmp_path):
    uninterrupted = tmp_path / "uninterrupted"
    split = tmp_path / "split"

    train(make_args(uninterrupted, episodes=2))
    train(make_args(split, episodes=1))
    resumed = make_args(split, episodes=1, fresh=False)
    resumed.resume = str(split / "training_state.pt")
    train(resumed)

    full_state = torch.load(uninterrupted / "training_state.pt", map_location="cpu", weights_only=False)
    resumed_state = torch.load(split / "training_state.pt", map_location="cpu", weights_only=False)

    assert full_state["episode"] == resumed_state["episode"] == 2
    assert full_state["record"] == resumed_state["record"]
    for team in (0, 1):
        for key, tensor in full_state["policies"][team].items():
            assert torch.equal(tensor, resumed_state["policies"][team][key])
        for key, value in full_state["optimizers"][team]["state"].items():
            for state_key, state_value in value.items():
                other = resumed_state["optimizers"][team]["state"][key][state_key]
                if isinstance(state_value, torch.Tensor):
                    assert torch.equal(state_value, other)
                else:
                    assert state_value == other
    assert np.array_equal(full_state["numpy_rng_state"][1], resumed_state["numpy_rng_state"][1])
    assert torch.equal(full_state["torch_rng_state"], resumed_state["torch_rng_state"])

    full_log = (uninterrupted / "training.jsonl").read_text(encoding="utf-8")
    split_log = (split / "training.jsonl").read_text(encoding="utf-8")
    assert full_log == split_log
