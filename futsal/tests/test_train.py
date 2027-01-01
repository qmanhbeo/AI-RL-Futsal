from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

import futsal_sim.train as train_module
from futsal_sim.ppo import PPOConfig, TeamPolicy
from futsal_sim.train import append_log_once, atomic_torch_save, reconcile_log, train


def make_args(out: Path, *, episodes: int = 1, fresh: bool = True, snapshot_every: int = 0, networks: int = 1) -> Namespace:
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
        snapshot_every=snapshot_every,
        matches_per_update=4,
        historical_fraction=0.5,
        golden_goal=False,
        reward="result",
        random_start=True,
        chance_fraction=0.5,
        hidden_size=16,
        networks=networks,
        min_log_std=-1.6,
        gamma=0.995,
        minibatch_size=32,
        entropy_coefficient=0.001,
    )


def read_log(path: Path) -> list[dict]:
    # Strict on purpose: any damaged line must fail the test.
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for record in records:
        record.pop("train_seconds", None)  # wall-clock time is the one non-deterministic field
    return records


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

    assert read_log(log_path) == [first, second]


def test_repeated_resume_keeps_every_earlier_log_record(tmp_path):
    out = tmp_path / "run"
    train(make_args(out))
    for _ in range(3):
        train(make_args(out, fresh=False))
    assert [record["episode"] for record in read_log(out / "training.jsonl")] == [1, 2, 3, 4]


def test_reconcile_moves_records_newer_than_checkpoint_to_sidecar(tmp_path):
    log_path = tmp_path / "training.jsonl"
    records = [{"episode": n, "score": [0, 0]} for n in (1, 2, 3)]
    for record in records:
        append_log_once(log_path, record)
    reconcile_log(log_path, records[1])
    assert read_log(log_path) == records[:2]
    assert read_log(tmp_path / "training.discarded.jsonl") == records[2:]


@pytest.mark.parametrize("crash_in", ["export_team_checkpoints", "append_log_once"])
def test_crash_after_checkpoint_recovers_to_uninterrupted_result(tmp_path, monkeypatch, crash_in):
    """Die just after episode 2's checkpoint, before its exports or its log line."""
    reference, crashed = tmp_path / "reference", tmp_path / "crashed"
    train(make_args(reference, episodes=3, snapshot_every=1))
    train(make_args(crashed, snapshot_every=1))

    real, calls = getattr(train_module, crash_in), []

    def dies_on_second_call(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:  # the first call is the resume-time repair
            raise RuntimeError("simulated crash")
        return real(*args, **kwargs)

    monkeypatch.setattr(train_module, crash_in, dies_on_second_call)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train(make_args(crashed, fresh=False, snapshot_every=1))
    monkeypatch.undo()
    train(make_args(crashed, fresh=False, snapshot_every=1))

    assert read_log(crashed / "training.jsonl") == read_log(reference / "training.jsonl")
    snapshots = sorted(path.relative_to(reference) for path in reference.glob("opponents/*/*.pt"))
    assert len(snapshots) == 8  # episodes 0-3 for two teams
    for name in snapshots:
        expected = torch.load(reference / name, weights_only=False)["model_state_dict"]
        actual = torch.load(crashed / name, weights_only=False)["model_state_dict"]
        assert all(torch.equal(expected[key], actual[key]) for key in expected)


def test_branching_leaves_source_run_untouched(tmp_path):
    source, branch = tmp_path / "source", tmp_path / "branch"
    train(make_args(source))
    before = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
    args = make_args(branch, fresh=False)
    args.resume = str(source / "training_state.pt")
    train(args)
    assert {path: path.read_bytes() for path in source.rglob("*") if path.is_file()} == before
    assert torch.load(branch / "training_state.pt", weights_only=False)["episode"] == 2
    with pytest.raises(FileExistsError, match="branch into"):
        train(args)


@pytest.mark.parametrize("fresh", [True, False])
def test_orphaned_log_is_not_mixed_into_a_new_run(tmp_path, fresh):
    append_log_once(tmp_path / "training.jsonl", {"episode": 1})
    with pytest.raises(FileExistsError, match="no training_state.pt"):
        train(make_args(tmp_path, fresh=fresh))


def test_resume_refuses_changed_settings(tmp_path):
    train(make_args(tmp_path / "run"))
    args = make_args(tmp_path / "run", fresh=False)
    args.seconds = 0.3
    with pytest.raises(ValueError, match="match_seconds"):
        train(args)


def test_resume_refuses_a_checkpoint_from_before_a_setting_existed(tmp_path):
    train(make_args(tmp_path / "run"))
    path = tmp_path / "run" / "training_state.pt"
    saved = torch.load(path, weights_only=False)
    for key in ("kickoff_rule", "stamina_sprint_cost"):  # as if trained by older code
        del saved["game_config"][key]
    torch.save(saved, path)
    with pytest.raises(ValueError, match="kickoff_rule: checkpoint='<absent>'"):
        train(make_args(tmp_path / "run", fresh=False))


def test_old_checkpoints_are_refused_with_the_commit_that_plays_them(tmp_path):
    from futsal_sim.ppo import load_policy
    path = tmp_path / "old.pt"
    torch.save({"observation_size": 47, "action_size": 7, "hidden_size": 16, "model_state_dict": {}}, path)
    with pytest.raises(ValueError, match="f9d50f5"):
        load_policy(path)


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


@pytest.mark.parametrize("networks", [1, 3])
def test_split_resume_matches_uninterrupted_training(tmp_path, networks):
    uninterrupted = tmp_path / "uninterrupted"
    split = tmp_path / "split"

    train(make_args(uninterrupted, episodes=3, snapshot_every=1, networks=networks))
    train(make_args(split, episodes=1, snapshot_every=1, networks=networks))
    resumed = make_args(split, episodes=2, fresh=False, snapshot_every=1, networks=networks)
    resumed.resume = str(split / "training_state.pt")
    train(resumed)

    full_state = torch.load(uninterrupted / "training_state.pt", map_location="cpu", weights_only=False)
    resumed_state = torch.load(split / "training_state.pt", map_location="cpu", weights_only=False)

    assert full_state["episode"] == resumed_state["episode"] == 3
    assert full_state["env_rng_states"] == resumed_state["env_rng_states"]
    for team in (0, 1):
        for key, tensor in full_state["policies"][team].items():
            assert torch.equal(tensor, resumed_state["policies"][team][key])
        assert len(full_state["optimizers"][team]) == networks
        for full, resumed_part in zip(full_state["optimizers"][team], resumed_state["optimizers"][team]):
            for key, value in full["state"].items():
                for state_key, state_value in value.items():
                    assert torch.equal(torch.as_tensor(state_value), torch.as_tensor(resumed_part["state"][key][state_key]))
    assert np.array_equal(full_state["numpy_rng_state"][1], resumed_state["numpy_rng_state"][1])
    assert torch.equal(full_state["torch_rng_state"], resumed_state["torch_rng_state"])

    log = read_log(uninterrupted / "training.jsonl")
    assert log == read_log(split / "training.jsonl")
    assert log[-1]["past_opponents"]  # frozen opponents took part in the comparison


def test_branching_may_change_match_format_but_not_physics(tmp_path):
    train(make_args(tmp_path / "a", snapshot_every=1))
    args = make_args(tmp_path / "b", fresh=False, snapshot_every=1)
    args.resume = str(tmp_path / "a" / "training_state.pt")
    args.seconds, args.golden_goal, args.matches_per_update = 0.4, True, 6
    train(args)
    assert read_log(tmp_path / "b" / "training.jsonl")[-1]["episode"] == 2
    assert (tmp_path / "b" / "opponents" / "team0" / "episode_000000.pt").exists()
    args.hidden_size, args.out = 8, str(tmp_path / "c")
    with pytest.raises(ValueError, match="hidden_size"):
        train(args)
    args.hidden_size, args.out, args.reserve_distance = 16, str(tmp_path / "d"), 12.0  # the reserve may be resized
    train(args)
    assert torch.load(tmp_path / "d" / "training_state.pt", weights_only=False)["game_config"]["reserve_distance"] == 12.0
    args.out, args.movement = str(tmp_path / "e"), "push"
    with pytest.raises(ValueError, match="movement"):
        train(args)


def test_separate_networks_learn_only_from_their_own_player():
    policy = TeamPolicy(47, 7, 16, networks=3)
    optimizers = [torch.optim.Adam(net.parameters(), lr=1e-2) for net in policy.players]
    rng = np.random.default_rng(0)
    observations = rng.normal(size=(20, 3, 47)).astype(np.float32)
    actions, log_probs, _ = policy.act(observations)
    assert actions.shape == (20, 3, 7)
    batch = {"observations": observations[:, 1], "actions": actions[:, 1], "log_probs": log_probs[:, 1],
             "advantages": rng.normal(size=20), "returns": rng.normal(size=20), "players": np.ones(20, dtype=int)}
    before = [[p.detach().clone() for p in net.parameters()] for net in policy.players]
    filler = {key: np.concatenate([np.zeros_like(value[:1]), value, np.zeros_like(value[:1])]) for key, value in batch.items()}
    filler["players"] = np.array([0, *batch["players"], 2])
    order = []
    original = train_module.ppo_update
    train_module.ppo_update = lambda net, opt, obs, *rest: order.append(len(obs)) or original(net, opt, obs, *rest)
    try:
        train_module.update_team(policy, optimizers, filler, PPOConfig(minibatch_size=30))
    finally:
        train_module.ppo_update = original
    assert order == [1, 20, 1]
    assert any(not torch.equal(a, b) for a, b in zip(before[1], policy.players[1].parameters()))
