"""Blocs C et D du rapport : nombre d'époques (3, 10, 30) et taille des batchs (32, 64, 256),
pour les deux récompenses et 3 graines.

    python run_epochs.py                 # 30 entraînements de 100 000 pas
    python run_epochs.py --jobs 2        # 2 runs en parallèle
    python run_epochs.py --quick         # test rapide (dossier results_epochs_quick/)

La référence (10 époques, batch 64, 2048 pas par mise à jour) est commune aux deux blocs.
Sorties : results_epochs/<expérience>/seed_<graine>/{curve.csv, summary.txt, config.txt, model.zip}
          results_epochs/epochs_recap.csv, figures/fig_epochs.png et figures/fig_batch.png
Un run déjà terminé (summary.txt présent) est ignoré.
Ce fichier est autonome : il contient son propre environnement, écrit d'après le rapport.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

N_CITIES, TEST_SEED, N_TEST = 20, 1234, 100
REWARDS, SEEDS = ["step", "final"], [0, 1, 2]
# réglages qui changent par rapport à la référence (un seul à la fois)
CONFIGS = {
    "default":  {},
    "epochs3":  {"n_epochs": 3},
    "epochs30": {"n_epochs": 30},
    "batch32":  {"batch_size": 32},
    "batch256": {"batch_size": 256},
}
TOTAL_STEPS, EVAL_EVERY = 100_000, 10_000
HP = dict(learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10, gamma=1.0, gae_lambda=0.95,
          clip_range=0.2, ent_coef=0.0, vf_coef=0.5, normalize_advantage=True)


class TSPEnv(gym.Env):
    """État : coordonnées (2n), ville courante (n), visitées (n), distances à la ville courante (n)."""

    def __init__(self, reward="final", n=N_CITIES):
        self.reward, self.n = reward, n
        self.action_space = spaces.Discrete(n)
        self.observation_space = spaces.Box(0.0, 2.0, (5 * n,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        given = options.get("coords") if options else None
        self.coords = self.np_random.random((self.n, 2)) if given is None else given
        self.current, self.length = 0, 0.0
        self.visited = np.zeros(self.n, dtype=bool)
        self.visited[0] = True
        return self._obs(), {}

    def _obs(self):
        one_hot = np.zeros(self.n)
        one_hot[self.current] = 1
        dist = np.linalg.norm(self.coords - self.coords[self.current], axis=1)
        return np.concatenate([self.coords.ravel(), one_hot, self.visited, dist]).astype(np.float32)

    def action_masks(self):
        mask = ~self.visited
        if not mask.any():            # état terminal : sb3 exige au moins une action
            mask[0] = True
        return mask

    def step(self, action):
        city = int(action)
        d = np.linalg.norm(self.coords[city] - self.coords[self.current])
        self.current = city
        self.visited[city] = True
        done = bool(self.visited.all())
        if done:
            d += np.linalg.norm(self.coords[0] - self.coords[city])
        self.length += d
        if self.reward == "step":
            r = -d
        else:
            r = -self.length if done else 0.0
        return self._obs(), float(r), done, False, {}


def test_instances():
    return np.random.default_rng(TEST_SEED).random((N_TEST, N_CITIES, 2))


def nearest_neighbour_mean():
    total = 0.0
    for c in test_instances():
        current, left = 0, set(range(1, N_CITIES))
        while left:
            nxt = min(left, key=lambda j: np.linalg.norm(c[current] - c[j]))
            total += np.linalg.norm(c[current] - c[nxt])
            left.remove(nxt)
            current = nxt
        total += np.linalg.norm(c[current] - c[0])
    return total / N_TEST


def evaluate(model):
    """Longueur moyenne sur les 100 instances de test, politique déterministe."""
    envs = [TSPEnv() for _ in range(N_TEST)]
    obs = np.stack([e.reset(options={"coords": c})[0] for e, c in zip(envs, test_instances())])
    for _ in range(N_CITIES - 1):
        masks = np.stack([e.action_masks() for e in envs])
        actions, _ = model.predict(obs, action_masks=masks, deterministic=True)
        obs = np.stack([e.step(a)[0] for e, a in zip(envs, actions)])
    return float(np.mean([e.length for e in envs]))


class Curve(BaseCallback):
    def __init__(self, every):
        super().__init__()
        self.every, self.next, self.rows = every, every, []

    def _on_training_start(self):
        self.rows.append((0, evaluate(self.model)))

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.rows.append((self.num_timesteps, evaluate(self.model)))
            self.next += self.every
        return True


def run_one(root, reward, name, seed, total, every):
    folder = os.path.join(root, f"{reward}_{name}", f"seed_{seed}")
    if os.path.exists(os.path.join(folder, "summary.txt")):
        return
    os.makedirs(folder, exist_ok=True)
    torch.set_num_threads(1)
    set_random_seed(seed)
    hp = {**HP, **CONFIGS[name]}
    model = MaskablePPO("MlpPolicy", TSPEnv(reward), seed=seed, device="cpu",
                        policy_kwargs=dict(net_arch=[128, 128]), verbose=0, **hp)
    curve = Curve(every)
    start = time.time()
    model.learn(total, callback=curve)
    seconds = time.time() - start
    # learn() s'arrête à un multiple de n_steps : la dernière mise à jour est évaluée ici
    final = evaluate(model)
    curve.rows.append((model.num_timesteps, final))
    with open(os.path.join(folder, "curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "length"])
        w.writerows(curve.rows)
    with open(os.path.join(folder, "config.txt"), "w") as f:
        for k, v in dict(hp, reward=reward, seed=seed, total_timesteps=total,
                         n_cities=N_CITIES, net_arch=[128, 128]).items():
            f.write(f"{k} = {v}\n")
    model.save(os.path.join(folder, "model.zip"))
    with open(os.path.join(folder, "summary.txt"), "w") as f:     # écrit en dernier
        f.write(f"final_length = {final:.4f}\nseconds = {seconds:.1f}\n")


def recap(root, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ppv = nearest_neighbour_mean()
    threshold = 1.5 * ppv
    rows, curves = [], {}
    for reward in REWARDS:
        for name, change in CONFIGS.items():
            hp = {**HP, **change}
            finals, reached, times, data = [], [], [], []
            for seed in SEEDS:
                folder = os.path.join(root, f"{reward}_{name}", f"seed_{seed}")
                with open(os.path.join(folder, "summary.txt")) as f:
                    info = dict(line.strip().split(" = ") for line in f)
                c = np.loadtxt(os.path.join(folder, "curve.csv"), delimiter=",", skiprows=1)
                finals.append(float(info["final_length"]))
                times.append(float(info["seconds"]))
                data.append(c)
                hit = c[c[:, 1] <= threshold, 0]
                if len(hit):
                    reached.append(hit[0])
            curves[reward, name] = np.array(data)
            rows.append([f"{reward}_{name}", reward, hp["n_epochs"], hp["batch_size"],
                         round(np.mean(finals), 3), round(np.std(finals), 3),
                         round(100 * (np.mean(finals) / ppv - 1), 1),
                         f"{len(reached)}/{len(SEEDS)}",
                         int(np.median(reached)) if reached else "--", round(np.mean(times))])
    header = ["experience", "recompense", "epoques", "batch", "longueur", "ecart_type",
              "ecart_ppv_%", "seuil_atteint", "pas_mediane", "temps_s"]
    with open(os.path.join(root, "epochs_recap.csv"), "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    print(f"Plus proche voisin : {ppv:.3f}   seuil : {threshold:.2f}")
    for r in [header] + rows:
        print("  ".join(f"{str(v):<14}" for v in r))

    os.makedirs(fig_dir, exist_ok=True)
    blocks = {
        "fig_epochs.png": [("epochs3", "3 époques"), ("default", "10 époques"), ("epochs30", "30 époques")],
        "fig_batch.png": [("batch32", "batch 32"), ("default", "batch 64"), ("batch256", "batch 256")],
    }
    for filename, members in blocks.items():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, reward, title in zip(axes, REWARDS, ["Récompense à chaque pas", "Récompense finale"]):
            for (name, label), color in zip(members, ["#eda100", "#2a78d6", "#4a3aa7"]):
                d = curves[reward, name]
                x, y = d[0, :, 0], d[:, :, 1]
                ax.plot(x, y.mean(0), color=color, label=label)
                ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15, lw=0)
            ax.axhline(ppv, color="black", ls=":", label="Plus proche voisin")
            ax.set_title(title)
            ax.set_xlabel("Pas d'entraînement")
        axes[0].set_ylabel("Longueur moyenne (test)")
        axes[0].legend(frameon=False)
        fig.savefig(os.path.join(fig_dir, filename), dpi=180, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    root, fig_dir = ("results_epochs_quick", "figures_quick") if a.quick else ("results_epochs", "figures")
    total, every = (4096, 2048) if a.quick else (TOTAL_STEPS, EVAL_EVERY)
    jobs = [(root, r, c, s, total, every) for r in REWARDS for c in CONFIGS for s in SEEDS]
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(run_one, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            f.result()
            _, r, c, s, _, _ = futures[f]
            print(f"[{i}/{len(jobs)}] {r}_{c} graine {s}", flush=True)
    recap(root, fig_dir)
