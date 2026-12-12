"""Entraîne un agent MaskablePPO et l'évalue.

    python train.py --n-cities 10 --features rank+ --reward-mode final --seed 0
"""
import argparse
import time
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from baselines import instances, nearest_neighbour, tour_length, VAL_SEED, TEST_SEED
from tsp_env import TSPEnv

N_ENVS = 8
# Réglages par défaut de Stable-Baselines3 (rollout = nombre total de pas avant chaque mise à jour)
DEFAULT_HP = dict(learning_rate=3e-4, rollout=2048, batch_size=64, n_epochs=10, gamma=0.99,
                  gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5)


def evaluate(model, coords, features, reward_mode="final"):
    """Politique déterministe sur un jeu d'instances (évaluation en lot)."""
    n = coords.shape[1]
    envs = [TSPEnv(n, features, reward_mode) for _ in coords]
    obs = np.stack([e.reset(options={"coords": c})[0] for e, c in zip(envs, coords)])
    for _ in range(n - 1):
        masks = np.stack([e.action_masks() for e in envs])
        actions, _ = model.predict(obs, action_masks=masks, deterministic=True)
        obs = np.stack([e.step(a)[0] for e, a in zip(envs, actions)])
    return np.array([e.length for e in envs]), [e.tour for e in envs]


class ValidationCurve(BaseCallback):
    """Longueur moyenne sur la VALIDATION avant l'entraînement, puis après des mises à jour."""
    def __init__(self, coords, features, every):
        super().__init__()
        self.coords, self.features, self.every = coords, features, every
        self.steps, self.scores, self.last = [], [], 0

    def _record(self):
        lengths, _ = evaluate(self.model, self.coords, self.features)
        self.steps.append(int(self.num_timesteps))
        self.scores.append(float(lengths.mean()))
        self.last = self.num_timesteps

    def _on_training_start(self):
        self._record()

    def _on_step(self):
        return True

    def _on_rollout_start(self):      # la politique vient d'être mise à jour
        if self.num_timesteps - self.last >= self.every:
            self._record()

    def _on_training_end(self):
        if self.steps[-1] != self.num_timesteps:
            self._record()


def train(n_cities=10, features="raw", reward_mode="final", seed=0, timesteps=61440,
          hp=None, every=4096, save_model=None):
    torch.set_num_threads(1)
    set_random_seed(seed)
    hp = {**DEFAULT_HP, **(hp or {})}
    rollout = hp.pop("rollout")
    env = DummyVecEnv([lambda: TSPEnv(n_cities, features, reward_mode) for _ in range(N_ENVS)])
    env.seed(seed)
    model = MaskablePPO("MlpPolicy", env, seed=seed, n_steps=rollout // N_ENVS, device="cpu",
                        verbose=0, **hp)
    curve = ValidationCurve(instances(n_cities, VAL_SEED), features, every)
    t0 = time.time()
    model.learn(timesteps, callback=curve)
    seconds = time.time() - t0
    test = instances(n_cities, TEST_SEED)
    lengths, tours = evaluate(model, test, features)
    if save_model:
        model.save(save_model)
    nn = np.mean([tour_length(c, nearest_neighbour(c)) for c in test])
    return dict(seed=seed, n_cities=n_cities, features=features, reward_mode=reward_mode,
                timesteps=timesteps, hp={**hp, "rollout": rollout}, val_steps=curve.steps,
                val_scores=curve.scores, test_mean=float(lengths.mean()), nn_mean=float(nn),
                test_lengths=lengths.tolist(), test_tours=[[int(i) for i in t] for t in tours],
                seconds=seconds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-cities", type=int, default=10)
    p.add_argument("--features", choices=["raw", "rel", "rank", "rank+"], default="raw")
    p.add_argument("--reward-mode", choices=["final", "step"], default="final")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=61440)
    p.add_argument("--save", default=None, help="fichier .zip où sauver le modèle")
    a = p.parse_args()
    r = train(a.n_cities, a.features, a.reward_mode, a.seed, a.timesteps, save_model=a.save)
    print("validation (pas, longueur) :", [(s, round(v, 3)) for s, v in zip(r["val_steps"], r["val_scores"])])
    print(f"TEST : PPO = {r['test_mean']:.3f} | plus proche voisin = {r['nn_mean']:.3f} | "
          f"gain = {100 * (1 - r['test_mean'] / r['nn_mean']):+.1f} % | {r['seconds']:.0f} s")
