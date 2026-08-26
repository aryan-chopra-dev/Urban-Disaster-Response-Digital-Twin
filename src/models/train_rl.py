"""
Phase I: RL + DQN Training

Trains Q-Learning (tabular) and DQN (deep) agents in the DisasterEnv
Gymnasium environment. Benchmarks both against the NearestResource
heuristic baseline. Saves trained DQN network weights.
"""

import json
import numpy as np
import torch
from pathlib import Path

from src.rl.disaster_env import DisasterEnv
from src.rl.policies.nearest_resource import NearestResourcePolicy
from src.rl.policies.q_learning import QLearningPolicy
from src.rl.policies.dqn_policy import DQNPolicy
from src.utils.logger import logger

np.random.seed(42)
torch.manual_seed(42)

ARTIFACTS_DIR = Path("models/rl")
METRICS_DIR   = Path("models/metrics")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

NUM_ZONES = 16
NUM_RESOURCES = 10
MAX_STEPS = 24

# ─── 1. Evaluation Utility ─────────────────────────────────────────────────
def evaluate_policy(env, policy, n_episodes=50, policy_name="Policy"):
    """Evaluates a policy over multiple episodes, returns mean stats."""
    total_rewards = []
    total_resolved = []
    total_unresolved = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        ep_reward = 0.0
        ep_resolved = 0

        for _ in range(MAX_STEPS):
            if hasattr(policy, "select_action"):
                if policy_name == "NearestResource":
                    action = policy.select_action(obs, num_zones=NUM_ZONES, num_resources=NUM_RESOURCES)
                else:
                    action = policy.select_action(obs)
            else:
                action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_resolved += info.get("resolved", 0)

            if terminated or truncated:
                break

        total_rewards.append(ep_reward)
        total_resolved.append(ep_resolved)
        total_unresolved.append(info.get("unresolved", 0))

    return {
        "mean_reward": float(np.mean(total_rewards)),
        "std_reward": float(np.std(total_rewards)),
        "mean_resolved": float(np.mean(total_resolved)),
        "mean_unresolved": float(np.mean(total_unresolved))
    }


env = DisasterEnv(num_zones=NUM_ZONES, num_resources=NUM_RESOURCES, max_steps=MAX_STEPS)
obs_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

# ─── 2. Baseline: Nearest Resource ─────────────────────────────────────────
logger.info("=== Evaluating NearestResource Baseline ===")
nearest_policy = NearestResourcePolicy()
nearest_metrics = evaluate_policy(env, nearest_policy, n_episodes=50, policy_name="NearestResource")
logger.info("NearestResource: mean_reward=%.2f mean_resolved=%.1f mean_unresolved=%.1f",
            nearest_metrics["mean_reward"], nearest_metrics["mean_resolved"], nearest_metrics["mean_unresolved"])

# ─── 3. Q-Learning Training ────────────────────────────────────────────────
logger.info("=== Training Q-Learning Agent (%d episodes) ===", 300)
q_agent = QLearningPolicy(action_dim=action_dim, lr=0.1, gamma=0.95, epsilon=0.3)

q_train_rewards = []
for ep in range(300):
    obs, info = env.reset(seed=ep)
    ep_reward = 0.0

    for _ in range(MAX_STEPS):
        action = q_agent.select_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        q_agent.update(obs, action, reward, next_obs, terminated)
        obs = next_obs
        ep_reward += reward
        if terminated or truncated:
            break

    q_train_rewards.append(ep_reward)
    if (ep + 1) % 100 == 0:
        logger.info("Q-Learning Episode %d: mean_reward(last50)=%.2f", ep+1, np.mean(q_train_rewards[-50:]))

# Evaluate trained Q-Learning
q_agent.epsilon = 0.0  # greedy for evaluation
q_metrics = evaluate_policy(env, q_agent, n_episodes=50, policy_name="QLearning")
logger.info("Q-Learning: mean_reward=%.2f mean_resolved=%.1f", q_metrics["mean_reward"], q_metrics["mean_resolved"])

# ─── 4. DQN Training ───────────────────────────────────────────────────────
logger.info("=== Training DQN Agent (%d episodes) ===", 500)
dqn_agent = DQNPolicy(
    obs_dim=obs_dim,
    action_dim=action_dim,
    lr=1e-3,
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=0.995,
    buffer_size=10000,
    batch_size=64,
    target_update_freq=50,
    hidden_dim=128
)

dqn_train_rewards = []
for ep in range(500):
    obs, info = env.reset(seed=ep)
    ep_reward = 0.0

    for _ in range(MAX_STEPS):
        action = dqn_agent.select_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        dqn_agent.store_transition(obs, action, reward, next_obs, terminated)
        loss = dqn_agent.train_step()
        obs = next_obs
        ep_reward += reward
        if terminated or truncated:
            break

    dqn_train_rewards.append(ep_reward)
    if (ep + 1) % 100 == 0:
        logger.info("DQN Episode %d: mean_reward(last50)=%.2f epsilon=%.3f",
                     ep+1, np.mean(dqn_train_rewards[-50:]), dqn_agent.epsilon)

# Save DQN model weights
dqn_path = ARTIFACTS_DIR / "dqn_policy.pt"
torch.save(dqn_agent.q_net.state_dict(), str(dqn_path))
logger.info("Saved DQN policy to %s", dqn_path)

# Evaluate trained DQN
dqn_agent.epsilon = 0.0  # greedy
dqn_metrics = evaluate_policy(env, dqn_agent, n_episodes=50, policy_name="DQN")
logger.info("DQN: mean_reward=%.2f mean_resolved=%.1f", dqn_metrics["mean_reward"], dqn_metrics["mean_resolved"])

# ─── 5. Save Comparison Metrics ────────────────────────────────────────────
metrics = {
    "environment": {
        "num_zones": NUM_ZONES,
        "num_resources": NUM_RESOURCES,
        "max_steps": MAX_STEPS,
        "obs_dim": int(obs_dim),
        "action_dim": int(action_dim)
    },

    "nearest_resource_baseline": nearest_metrics,
    "q_learning": {
        "train_episodes": 300,
        **q_metrics
    },
    "dqn": {
        "train_episodes": 500,
        "hidden_dim": 128,
        **dqn_metrics
    },
    "best_policy": "dqn" if dqn_metrics["mean_reward"] > q_metrics["mean_reward"] else "q_learning"
}

metrics_path = METRICS_DIR / "rl_metrics.json"
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print("\n=== PHASE I: RL + DQN TRAINING COMPLETE ===")
print(f"Environment       : {NUM_ZONES} zones, {NUM_RESOURCES} resources, {MAX_STEPS} steps/episode")
print(f"NearestResource   : reward={nearest_metrics['mean_reward']:.2f} resolved={nearest_metrics['mean_resolved']:.1f}")
print(f"Q-Learning (300ep): reward={q_metrics['mean_reward']:.2f} resolved={q_metrics['mean_resolved']:.1f}")
print(f"DQN (500ep)       : reward={dqn_metrics['mean_reward']:.2f} resolved={dqn_metrics['mean_resolved']:.1f}")
print(f"Best Policy       : {metrics['best_policy']}")
print(f"Artifacts         : {ARTIFACTS_DIR}")
print(f"Metrics           : {metrics_path}")
