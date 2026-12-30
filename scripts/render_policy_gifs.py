"""Replay the policies saved by scripts/train_demo_policy.py and write the README animations to assets/gifs/.

    python scripts/render_policy_gifs.py --policies demo_policies

Rollouts are greedy (always the preferred action), except in the scenes listed in SAMPLED, where actions are drawn from
the policy as during training. The tasks are deterministic, so a greedy rollout is the only one a policy can produce; a
sampled one is the first (lowest seed) that ends the way most of 200 sampled episodes end. Captions (actions, return)
are read from the rollout itself. assets/gifs/rollouts.json records every rollout and the outcomes of the 200 episodes.
"""
import argparse
import json
import os
import warnings
from collections import Counter

import numpy as np
import stable_baselines3
import torch
from PIL import Image, ImageDraw, ImageFont

from train_demo_policy import make_env

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIFS = os.path.join(ROOT, "assets", "gifs")
BG, INK, MUTED = "#ffffff", "#1c1f24", "#5b626d"

# file name -> panels (environment, algorithm, snapshot step, heading), frames of the 100-step episode to show
SCENES = {
    "corridor_trap": [("MiniGrid-EHRCorridorM-Trap-v0", "PPO", s, h) for s, h in
                      [(20000, "PPO after 20k steps"), (300000, "PPO after 300k steps")]],
    "key_bonus": [("MiniGrid-DoorKey-6x6-v0", "DQN", 600000, "DQN, no bonus"),
                  ("MiniGrid-DoorKey-6x6-PickupShaped-v0", "DQN", 600000, "DQN, key-pickup bonus")],
    "gallery": [("MiniGrid-LavaGapS6-v0", "PPO", 700000, "LavaGapS6"),
                ("MiniGrid-DoorKey-5x5-v0", "PPO", 150000, "DoorKey-5x5"),
                ("MiniGrid-MultiRoom-N2-S4-v0", "PPO", 450000, "MultiRoom-N2-S4")],
    "corridor_coins": [("MiniGrid-EHRCorridorL-Coins-v0", "PPO", 450000, "Long corridor with coins, PPO")],
}
SAMPLED = {"corridor_trap"}
PANEL_W = {"gallery": 250, "corridor_coins": 420}


def font(size, bold=False):
    import matplotlib
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name), size)


def play(model, env, seed=None, draw=True):
    """One episode, greedy if seed is None. Frames are (picture, action count, return so far)."""
    if seed is not None:
        torch.manual_seed(seed)
    obs, _ = env.reset(seed=0)
    g = env.unwrapped.grid  # crop to the part of the grid that holds walls (MultiRoom's rooms fill a small corner)
    used = [(x, y) for x in range(g.width) for y in range(g.height) if g.get(x, y) is not None]
    (x0, y0), (x1, y1) = np.min(used, axis=0) * 32, (np.max(used, axis=0) + 1) * 32

    def grid():
        return env.unwrapped.get_frame(highlight=False, tile_size=32)[y0:y1, x0:x1] if draw else None

    frames, total, done, carried = [(grid(), 0, 0.0)], 0.0, False, False
    while not done:
        action, _ = model.predict(np.asarray(obs), deterministic=seed is None)
        obs, r, term, trunc, _ = env.step(int(action))
        total, done = total + float(r), term or trunc
        carried |= env.unwrapped.carrying is not None
        frames.append((grid(), len(frames), total))
    return dict(frames=frames, steps=len(frames) - 1, ret=round(total, 3), terminated=bool(term), picked_up_object=carried)


def rollout(policies, env_name, algo, step, sampled):
    path = os.path.join(policies, f"{env_name}__{algo}", f"step{step}.zip")
    model, env = getattr(stable_baselines3, algo).load(path, device="cpu"), make_env(env_name)
    if not sampled:
        return play(model, env)
    returns = [play(model, env, seed, draw=False)["ret"] for seed in range(200)]
    common = Counter(returns).most_common(1)[0][0]
    out = play(model, env, returns.index(common))
    out.update(sampled_seed=returns.index(common), returns_of_200_sampled_episodes=dict(Counter(returns)))
    return out


def panel(frame, heading, width, height, tag):
    img, t, ret = frame
    im = Image.fromarray(img)
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    out = Image.new("RGB", (width, height + 48), BG)
    d = ImageDraw.Draw(out)
    d.text((0, 2), heading, font=font(13, True), fill=INK)
    out.paste(im, (0, 24 + (height - im.height) // 2))
    d.text((0, height + 29), f"action {t}   return {ret:g}{tag}", font=font(12), fill=MUTED)
    return out


def make_gif(name, panels, policies, max_steps=40, hold=9):
    runs = [rollout(policies, e, a, s, name in SAMPLED) for e, a, s, _ in panels]
    w = PANEL_W.get(name, 330)
    h = max(round(r["frames"][0][0].shape[0] * w / r["frames"][0][0].shape[1]) for r in runs)
    n = min(max(r["steps"] for r in runs), max_steps)
    seq = []
    for t in range(n + 1):
        ims = []
        for r, p in zip(runs, panels):
            f = r["frames"][min(t, r["steps"])]
            ims.append(panel(f, p[3], w, h, "   (end)" if t >= r["steps"] else ""))
        sheet = Image.new("RGB", (len(ims) * w + (len(ims) - 1) * 16 + 16, h + 64), BG)
        for k, im in enumerate(ims):
            sheet.paste(im, (8 + k * (w + 16), 8))
        seq.append(sheet)
    pal = seq[len(seq) // 2].quantize(128)
    seq = [s.quantize(palette=pal, dither=Image.Dither.NONE) for s in seq]
    seq[0].save(os.path.join(GIFS, name + ".gif"), save_all=True, append_images=seq[1:], loop=0, optimize=True,
                duration=[500] + [170] * (len(seq) - 2) + [170 * hold])
    return [dict(env=e, algo=a, policy_step=s, **{k: v for k, v in r.items() if k != "frames"})
            for (e, a, s, _), r in zip(panels, runs)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policies", default="demo_policies")
    a = p.parse_args()
    torch.set_num_threads(1)
    os.makedirs(GIFS, exist_ok=True)
    out = {name: make_gif(name, panels, a.policies) for name, panels in SCENES.items()}
    json.dump(out, open(os.path.join(GIFS, "rollouts.json"), "w"), indent=2)
    print(json.dumps(out, indent=1))
