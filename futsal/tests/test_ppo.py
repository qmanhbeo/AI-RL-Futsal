import numpy as np
import torch

from futsal_sim.ppo import ActorCritic, PPOConfig, generalized_advantage_estimate, ppo_update


def test_policy_outputs_bounded_continuous_actions():
    policy = ActorCritic(38, 7)
    actions, logp, values = policy.act(np.zeros((3, 38), dtype=np.float32))
    assert actions.shape == (3, 7)
    assert logp.shape == (3,)
    assert values.shape == (3,)
    assert np.all(actions >= -1.0) and np.all(actions <= 1.0)
    assert np.isfinite(logp).all() and np.isfinite(values).all()


def test_terminal_outcome_propagates_through_gae():
    rewards = np.zeros((3, 3), dtype=np.float32)
    rewards[-1] = 1.0
    values = np.zeros_like(rewards)
    advantages, returns = generalized_advantage_estimate(rewards, values, 0.99, 0.95)
    assert np.all(advantages[:, :] > 0)
    assert np.allclose(advantages, returns)


def test_ppo_update_changes_parameters():
    torch.manual_seed(3)
    policy = ActorCritic(38, 7)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    obs = np.random.default_rng(2).normal(size=(12, 38)).astype(np.float32)
    actions, logp, _ = policy.act(obs)
    before = [p.detach().clone() for p in policy.parameters()]
    stats = ppo_update(
        policy, optimizer, obs, actions, logp,
        np.linspace(-1, 1, 12, dtype=np.float32),
        np.linspace(-0.5, 0.5, 12, dtype=np.float32),
        PPOConfig(update_epochs=1, minibatch_size=6),
    )
    assert stats["samples"] == 12
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters()))
