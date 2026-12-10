"""Evaluate a fixed policy on the deterministic 6 m V3 scenario."""
import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from felis0.env import FelisRightingEnv


def evaluate(model, episodes=3, seed=2000):
    """Run separate fixed nominal episodes and report physical outcomes."""
    env = FelisRightingEnv()
    results = []
    for index in range(episodes):
        obs, _ = env.reset(seed=seed+index)
        total = 0.
        terms = {}
        for _ in range(200):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            for name, value in info['reward_terms'].items():
                terms[name] = terms.get(name, 0.) + float(value)
            if terminated or truncated:
                break
        results.append(dict(seed=seed+index, success=bool(info['is_success']),
                            reason=info['terminated_reason'], reward=total,
                            elapsed_s=info['elapsed_s'], tilt_deg=info.get('tilts_deg'),
                            contact=info.get('contact_class'), drift=info.get('H_drift_norm'),
                            terms=terms))
    env.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--seed', type=int, default=2000)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error('--episodes must be positive')
    model = PPO.load(args.checkpoint, device='cpu')
    print(json.dumps(evaluate(model, args.episodes, args.seed), indent=2))


if __name__ == '__main__':
    main()
