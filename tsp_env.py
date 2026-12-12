"""Environnement Gymnasium du TSP euclidien.

Un épisode = n-1 décisions (choisir la ville suivante) depuis la ville 0, puis retour à 0.

reward_mode : "final" -> 0 à chaque étape, -(longueur totale) à la dernière (cadre du Sujet 4)
              "step"  -> -(distance parcourue) à chaque étape, retour compté à la fin
              Le retour total est identique : seule sa répartition dans le temps change.

features    : "raw"   coordonnées, villes visitées, ville courante          (action = indice de ville)
              "rel"   par ville : position absolue et relative, distance, drapeaux (action = indice)
              "rank"  villes restantes triées par distance ; action = rang k (0 = plus proche voisin)
              "rank+" "rank" + anticipation : distance de chaque candidate à sa plus proche voisine
                      restante et distance moyenne aux villes restantes
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class TSPEnv(gym.Env):
    def __init__(self, n_cities=10, features="raw", reward_mode="final"):
        super().__init__()
        assert features in ("raw", "rel", "rank", "rank+") and reward_mode in ("final", "step")
        self.n, self.features, self.reward_mode = n_cities, features, reward_mode
        n = n_cities
        self.action_space = spaces.Discrete(n - 1 if features.startswith("rank") else n)
        size = {"raw": 4 * n, "rel": 8 * n, "rank": 5 * (n - 1) + 1, "rank+": 7 * (n - 1) + 1}[features]
        self.observation_space = spaces.Box(-2.0, 2.0, (size,), np.float32)
        self.coords = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "coords" in options:
            self.coords = np.asarray(options["coords"], dtype=np.float64)
        else:
            self.coords = self.np_random.random((self.n, 2))
        self.dist = np.linalg.norm(self.coords[:, None] - self.coords[None], axis=-1)
        self.current, self.tour, self.length = 0, [0], 0.0
        self.visited = np.zeros(self.n, dtype=bool)
        self.visited[0] = True
        return self._obs(), {}

    def _ranked(self):
        """Villes non visitées, de la plus proche à la plus lointaine."""
        left = np.flatnonzero(~self.visited)
        return left[np.argsort(self.dist[self.current, left], kind="stable")]

    def action_masks(self):
        if self.features.startswith("rank"):
            mask = np.zeros(self.n - 1, dtype=bool)
            mask[: int((~self.visited).sum())] = True
        else:
            mask = ~self.visited
        if not mask.any():                # état terminal : masque non vide exigé par sb3
            mask[0] = True
        return mask

    def _obs(self):
        c, n = self.coords, self.n
        cur = np.zeros(n)
        cur[self.current] = 1
        if self.features == "raw":
            obs = np.concatenate([c.ravel(), self.visited, cur])
        elif self.features == "rel":
            start = np.zeros(n)
            start[0] = 1
            obs = np.column_stack([c, c - c[self.current], self.dist[self.current],
                                   self.visited, cur, start]).ravel()
        else:
            plus = self.features == "rank+"
            k = 7 if plus else 5
            table = np.zeros((n - 1, k))
            left = self._ranked()
            m = len(left)
            if m:
                table[:m, 0] = self.dist[self.current, left]
                table[:m, 1:3] = c[left] - c[self.current]
                table[:m, 3] = self.dist[0, left]
                table[:m, 4] = 1
                if plus:
                    sub = self.dist[np.ix_(left, left)]
                    if m > 1:
                        table[:m, 5] = np.where(np.eye(m, dtype=bool), np.inf, sub).min(1)
                        table[:m, 6] = sub.sum(1) / (m - 1)
                    else:                 # dernière ville : ensuite on rentre au départ
                        table[0, 5] = table[0, 6] = self.dist[0, left[0]]
            obs = np.append(table.ravel(), self.visited.mean())
        return obs.astype(np.float32)

    def step(self, action):
        action = int(action)
        if self.features.startswith("rank"):
            left = self._ranked()
            city = int(left[min(action, len(left) - 1)])
        else:
            city = action
            assert not self.visited[city], "ville déjà visitée (masque non respecté)"
        d = self.dist[self.current, city]
        self.current = city
        self.visited[city] = True
        self.tour.append(city)
        done = bool(self.visited.all())
        if done:
            d += self.dist[city, 0]
        self.length += d
        if self.reward_mode == "step":
            reward = -d
        else:
            reward = -self.length if done else 0.0
        info = {"length": self.length, "tour": self.tour} if done else {}
        return self._obs(), float(reward), done, False, info
