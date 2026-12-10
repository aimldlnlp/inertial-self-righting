"""Bounded CPU PPO training for the validated V3 environment."""
import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from felis0.env import FelisRightingEnv
from felis0.evaluate import evaluate


class ValidationCallback(BaseCallback):
    """Save periodic checkpoints and rank fixed nominal validation results."""
    def __init__(self, out, frequency, episodes):
        super().__init__()
        self.out, self.frequency, self.episodes = out, frequency, episodes
        self.best = None

    def _on_step(self):
        if self.num_timesteps % self.frequency:
            return True
        start = time.perf_counter()
        results = evaluate(self.model, self.episodes)
        score = (sum(item['success'] for item in results),
                 sum(item['reward'] for item in results)/len(results))
        self.model.save(self.out/f'checkpoint-{self.num_timesteps}')
        if self.best is None or score > self.best:
            self.best = score
            self.model.save(self.out/'best_model')
        record = dict(steps=self.num_timesteps, episodes=results, score=score,
                      wall_s=time.perf_counter()-start)
        with (self.out/'validation.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps(record)+'\n')
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/ppo.yaml'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if args.steps is not None:
        cfg['total_timesteps'] = args.steps
    if args.seed is not None:
        cfg['seed'] = args.seed
    if cfg['device'] != 'cpu' or cfg['total_timesteps'] <= 0 or cfg['total_timesteps'] > 100000:
        raise ValueError('CPU training requires between 1 and 100000 requested steps')
    if cfg['n_steps'] % cfg['batch_size'] or cfg['eval_frequency'] <= 0:
        raise ValueError('Invalid rollout batch or evaluation frequency')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(cfg['torch_threads'])
    env = Monitor(FelisRightingEnv(), str(args.out/'monitor.csv'),
                  info_keywords=('is_success', 'terminated_reason'))
    sources = [Path(__file__), Path(__file__).with_name('evaluate.py'),
               Path(__file__).with_name('env.py'), Path(__file__).with_name('v3.py'),
               Path(__file__).with_name('physics.py'), Path(__file__).with_name('verification.py'),
               Path(__file__).parent/'assets/felis0_v3_dynamic.xml']
    metadata = dict(config=cfg, scenario='V3 inverted 6 m', platform=platform.platform(),
                    processor=platform.processor(), device='cpu',
                    versions={p: importlib.metadata.version(p) for p in
                              ('mujoco','gymnasium','stable-baselines3','torch','numpy')},
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    selection='maximum validation success count, then mean reward, including final model',
                    validation='fixed inverted 6 m; seeds 2000-2002, deterministic reset')
    (args.out/'resolved.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    model = PPO('MlpPolicy', env, device='cpu', seed=cfg['seed'], n_steps=cfg['n_steps'],
                batch_size=cfg['batch_size'], n_epochs=cfg['n_epochs'], learning_rate=cfg['learning_rate'],
                gamma=cfg['gamma'], gae_lambda=cfg['gae_lambda'], clip_range=cfg['clip_range'],
                verbose=0, policy_kwargs=dict(net_arch=dict(pi=[64,64], vf=[64,64])))
    callback = ValidationCallback(args.out, cfg['eval_frequency'], cfg['eval_episodes'])
    start = time.perf_counter()
    try:
        model.learn(total_timesteps=cfg['total_timesteps'], callback=callback)
        model.save(args.out/'final_model')
        final_before = evaluate(model, cfg['eval_episodes'])
        final_score = (sum(item['success'] for item in final_before),
                       sum(item['reward'] for item in final_before)/len(final_before))
        if callback.best is None or final_score > callback.best:
            callback.best = final_score
            model.save(args.out/'best_model')
        reloaded = PPO.load(args.out/'final_model.zip', device='cpu')
        final_after = evaluate(reloaded, cfg['eval_episodes'])
        summary = dict(requested_steps=cfg['total_timesteps'], actual_steps=model.num_timesteps,
                       wall_s=time.perf_counter()-start, final_evaluation=final_after,
                       reload_exact_match=final_before == final_after,
                       best_selection_score=callback.best)
        (args.out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(json.dumps(summary, indent=2))
        if not summary['reload_exact_match']:
            raise RuntimeError('Saved policy does not reproduce evaluation')
    finally:
        env.close()


if __name__ == '__main__':
    main()
