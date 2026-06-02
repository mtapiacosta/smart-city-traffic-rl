"""
Baseline policy evaluation for the TrafficEnv reinforcement-learning environment.

Runs two non-learned policies over many episodes to characterise the environment
and establish a benchmark for a trained agent:

  1. Random  — sample a uniform random action each step.
  2. Greedy  — change the signal phase whenever any lane exceeds a threshold.

Reproduces the baseline numbers reported in the README's Results section.

Usage:
    python src/evaluate_baselines.py
"""

import os
import sys

import numpy as np

# Make the rl/ package importable regardless of the current working directory.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl"))

from env import TrafficEnv  # noqa: E402

N_EPISODES = 100
GREEDY_THRESHOLD = 40
SEED = 42


def run_policy(env, choose_action, n_episodes=N_EPISODES):
    """Run a policy for n_episodes and collect per-episode reward and waiting counts.

    Args:
        env: a TrafficEnv instance.
        choose_action: callable mapping an observation to an action (0 or 1).
        n_episodes: number of episodes to simulate.

    Returns:
        (mean_reward, std_reward, avg_waiting_per_step)
    """
    episode_rewards = []
    waiting_totals = []  # sum of vehicle counts across every step
    waiting_steps = 0    # number of steps counted

    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action = choose_action(obs)
            obs, reward, done, _ = env.step(action)
            total_reward += reward
            waiting_totals.append(np.sum(obs))
            waiting_steps += 1
        episode_rewards.append(total_reward)

    episode_rewards = np.array(episode_rewards, dtype=np.float64)
    mean_reward = episode_rewards.mean()
    std_reward = episode_rewards.std()
    avg_waiting = sum(waiting_totals) / waiting_steps
    return mean_reward, std_reward, avg_waiting


def random_policy(env):
    """Uniform random action sampling."""
    return lambda obs: env.action_space.sample()


def greedy_policy(threshold=GREEDY_THRESHOLD):
    """Change the phase (action 1) if any lane exceeds the threshold, else maintain (0)."""
    return lambda obs: 1 if np.max(obs) > threshold else 0


def main():
    np.random.seed(42)

    env = TrafficEnv()
    env.action_space.seed(SEED)

    rnd = run_policy(env, random_policy(env))
    grd = run_policy(env, greedy_policy())

    header = f"| {'Policy':<42} | {'Mean episode reward':>20} | {'Avg waiting vehicles/step':>26} |"
    sep = "|" + "-" * 44 + "|" + "-" * 22 + "|" + "-" * 28 + "|"

    print(f"\nBaseline evaluation over {N_EPISODES} episodes (seed={SEED})\n")
    print(header)
    print(sep)
    print(
        f"| {'Random (uniform action sampling)':<42} "
        f"| {rnd[0]:>9.1f} ± {rnd[1]:<8.1f} | {rnd[2]:>26.1f} |"
    )
    print(
        f"| {f'Greedy (switch if any lane > {GREEDY_THRESHOLD} vehicles)':<42} "
        f"| {grd[0]:>9.1f} ± {grd[1]:<8.1f} | {grd[2]:>26.1f} |"
    )
    print()


if __name__ == "__main__":
    main()
