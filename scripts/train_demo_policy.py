"""Train one demo policy with the study's settings and save it at several stages, for the README animations.

The 1,830 study runs logged episodes but not network weights, so the animations need fresh runs. Environment
wrappers, networks and hyperparameters are those of scripts/train_logged.py (setting: PPO n_steps=128, DQN with
epsilon decaying over 500k steps). These runs illustrate behaviour; no number in the report comes from them.

    python scripts/train_demo_policy.py --algo PPO --env MiniGrid-EHRCorridorM-Trap-v0 --cap 150000 \
        --snapshots 0 25000 150000 --out demo_policies

Writes <out>/<env>__<algo>/step<N>.zip and info.json.
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
import torch.nn as nn
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv


def make_env(name):
    import effective_horizon  # noqa: F401  (registers the BRIDGE environments)
    if "EHR" in name:
        import custom_envs  # noqa: F401  (registers our corridor tasks)
    return gym.make(f"BRIDGE/{name}")


class Snapshots(BaseCallback):
    def __init__(self, steps, out):
        super().__init__()
        self.todo, self.out, self.returns = sorted(steps), out, []

    def save(self):
        self.model.save(os.path.join(self.out, f"step{self.todo.pop(0)}"))

    def _on_training_start(self):
        while self.todo and self.todo[0] == 0:
            self.save()

    def _on_step(self):
        self.returns += [(self.num_timesteps, float(i["episode"]["r"])) for i in self.locals["infos"] if "episode" in i]
        while self.todo and self.num_timesteps >= self.todo[0]:
            self.save()
        return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["PPO", "DQN"], required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--cap", type=int, required=True)
    p.add_argument("--snapshots", type=int, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="demo_policies")
    a = p.parse_args()
    torch.set_num_threads(1)
    out = os.path.join(a.out, f"{a.env}__{a.algo}")
    os.makedirs(out, exist_ok=True)
    env = make_vec_env(lambda: make_env(a.env), n_envs=8 if a.algo == "PPO" else 1, seed=a.seed, vec_env_cls=DummyVecEnv)
    if a.algo == "PPO":
        args = dict(n_steps=128, n_epochs=4, batch_size=256, gamma=0.99, learning_rate=2.5e-4, clip_range=0.1,
                    vf_coef=0.5, ent_coef=0.01)
    else:  # epsilon falls from 1 to 0.01 over the first 500k steps, whatever the cap
        args = dict(buffer_size=100_000, learning_rate=1e-4, batch_size=32, gamma=0.99, learning_starts=0,
                    target_update_interval=1000, train_freq=4, gradient_steps=1, exploration_final_eps=0.01,
                    exploration_fraction=500_000 / a.cap)
    model = getattr(stable_baselines3, a.algo)("MlpPolicy", env, seed=a.seed, device="cpu",
                                               policy_kwargs={"activation_fn": nn.ReLU}, **args)
    cb, t0 = Snapshots([s for s in a.snapshots if s <= a.cap], out), time.time()
    model.learn(total_timesteps=a.cap, callback=cb)
    while cb.todo:
        cb.save()
    info = dict(vars(a), args=args, sb3=stable_baselines3.__version__, torch=torch.__version__,
                last100_mean_return=float(np.mean([r for _, r in cb.returns[-100:]])), seconds=round(time.time() - t0))
    json.dump(info, open(os.path.join(out, "info.json"), "w"), indent=2)
    print(a.env, a.algo, "last-100 mean return", info["last100_mean_return"], info["seconds"], "s")
