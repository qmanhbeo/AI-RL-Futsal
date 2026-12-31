from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    """Shared continuous-control policy and value baseline."""

    def __init__(self, observation_size: int, action_size: int = 7, hidden_size: int = 64, min_log_std: float = -3.0):
        super().__init__()
        self.min_log_std = min_log_std  # keeps some exploration alive late in training
        self.actor = nn.Sequential(
            nn.Linear(observation_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, action_size),
        )
        self.critic = nn.Sequential(
            nn.Linear(observation_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_size,), -0.6))

    def _distribution(self, observations: torch.Tensor) -> Normal:
        mean = self.actor(observations)
        std = self.log_std.clamp(self.min_log_std, 0.5).exp().expand_as(mean)
        return Normal(mean, std)

    @staticmethod
    def _squash_log_prob(dist: Normal, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        correction = torch.log(1.0 - action.square() + 1e-6)
        return (dist.log_prob(latent) - correction).sum(dim=-1)

    @torch.no_grad()
    def act(self, observations: np.ndarray | torch.Tensor, deterministic: bool = False):
        obs = torch.as_tensor(observations, dtype=torch.float32, device=next(self.parameters()).device)
        dist = self._distribution(obs)
        latent = dist.mean if deterministic else dist.sample()
        action = torch.tanh(latent)
        log_prob = self._squash_log_prob(dist, latent, action)
        value = self.critic(obs).squeeze(-1)
        return action.cpu().numpy(), log_prob.cpu().numpy(), value.cpu().numpy()

    def evaluate_actions(self, observations: torch.Tensor, actions: torch.Tensor):
        dist = self._distribution(observations)
        clipped = actions.clamp(-0.999999, 0.999999)
        latent = torch.atanh(clipped)
        log_prob = self._squash_log_prob(dist, latent, clipped)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(observations).squeeze(-1)
        return log_prob, entropy, value


class TeamPolicy(nn.Module):
    """Controls three players with one shared network, or with one network each."""

    def __init__(self, observation_size: int, action_size: int = 7, hidden_size: int = 64, networks: int = 1,
                 min_log_std: float = -3.0):
        super().__init__()
        if networks not in (1, 3):
            raise ValueError("networks must be 1 (shared) or 3 (one per player)")
        self.players = nn.ModuleList(ActorCritic(observation_size, action_size, hidden_size, min_log_std)
                                     for _ in range(networks))

    def act(self, observations: np.ndarray, deterministic: bool = False):
        """Observations are shaped [match, player, feature]."""
        if len(self.players) == 1:
            return self.players[0].act(observations, deterministic)
        parts = [net.act(observations[:, i], deterministic) for i, net in enumerate(self.players)]
        return tuple(np.stack(items, axis=1) for items in zip(*parts))


def load_policy(path: str | Path) -> TeamPolicy:
    """Load a frozen team policy from a per-team checkpoint or snapshot."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    from .env import BatchFutsalEnv
    if checkpoint["observation_size"] != BatchFutsalEnv.OBSERVATION_SIZE:
        raise ValueError(
            f"{path} was trained on {checkpoint['observation_size']} observations but this simulator gives "
            f"{BatchFutsalEnv.OBSERVATION_SIZE}; play 47-observation checkpoints "
            "(experiment 02 and earlier) with commit f9d50f5 and 51-observation ones with commit c7cfb69")
    policy = TeamPolicy(checkpoint["observation_size"], checkpoint["action_size"], checkpoint["hidden_size"],
                        checkpoint.get("networks", 1), checkpoint.get("min_log_std", -3.0))
    weights = checkpoint["model_state_dict"]
    if not any(key.startswith("players.") for key in weights):  # experiment 01 stored the shared network directly
        weights = {f"players.0.{key}": value for key, value in weights.items()}
    policy.load_state_dict(weights)
    policy.eval()
    return policy


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.005
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 256


def generalized_advantage_estimate(
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE for a terminal episode; arrays have [time, players] dimensions."""
    if rewards.shape != values.shape or rewards.ndim != 2:
        raise ValueError("rewards and values must share [time, players] shape")
    advantages = np.zeros_like(rewards, dtype=np.float32)
    running = np.zeros(rewards.shape[1], dtype=np.float32)
    next_value = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * gae_lambda * running
        advantages[t] = running
        next_value = values[t]
    return advantages, advantages + values


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    observations: np.ndarray,
    actions: np.ndarray,
    old_log_probs: np.ndarray,
    advantages: np.ndarray,
    returns: np.ndarray,
    config: PPOConfig,
) -> dict[str, float]:
    device = next(model.parameters()).device
    obs = torch.as_tensor(observations, dtype=torch.float32, device=device)
    act = torch.as_tensor(actions, dtype=torch.float32, device=device)
    old_lp = torch.as_tensor(old_log_probs, dtype=torch.float32, device=device)
    adv = torch.as_tensor(advantages, dtype=torch.float32, device=device)
    ret = torch.as_tensor(returns, dtype=torch.float32, device=device)
    if obs.shape[0] == 0:
        raise ValueError("cannot update PPO with an empty rollout")
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    n = obs.shape[0]
    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    for _ in range(config.update_epochs):
        order = torch.randperm(n, device=device)
        for ids in order.split(config.minibatch_size):
            new_lp, entropy, value = model.evaluate_actions(obs[ids], act[ids])
            ratio = torch.exp(new_lp - old_lp[ids])
            unclipped = ratio * adv[ids]
            clipped = torch.clamp(ratio, 1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon) * adv[ids]
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = 0.5 * (value - ret[ids]).square().mean()
            entropy_mean = entropy.mean()
            loss = policy_loss + config.value_coefficient * value_loss - config.entropy_coefficient * entropy_mean
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            policy_losses.append(float(policy_loss.detach().cpu()))
            value_losses.append(float(value_loss.detach().cpu()))
            entropies.append(float(entropy_mean.detach().cpu()))
    return {
        "policy_loss": float(np.mean(policy_losses)),
        "value_loss": float(np.mean(value_losses)),
        "entropy": float(np.mean(entropies)),
        "samples": float(n),
    }
