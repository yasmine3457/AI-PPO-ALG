"""Jeux d'instances fixes et méthodes de référence (hasard, plus proche voisin, optimum)."""
import itertools
import numpy as np

VAL_SEED, TEST_SEED, N_EVAL = 777, 12345, 100


def instances(n, seed, count=N_EVAL):
    return np.random.default_rng(seed).random((count, n, 2))


def tour_length(c, tour):
    p = c[list(tour)]
    return float(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum())


def nearest_neighbour(c):
    """Plus proche voisin depuis la ville 0 (même départ que l'agent)."""
    tour, left = [0], set(range(1, len(c)))
    while left:
        nxt = min(sorted(left), key=lambda j: np.linalg.norm(c[tour[-1]] - c[j]))
        tour.append(nxt)
        left.remove(nxt)
    return tour


def held_karp(c):
    """Tournée optimale par programmation dynamique (n <= 13)."""
    n = len(c)
    d = np.linalg.norm(c[:, None] - c[None], axis=-1)
    m = n - 1
    cost = np.full((1 << m, m), np.inf)
    parent = np.zeros((1 << m, m), dtype=int)
    for j in range(m):
        cost[1 << j, j] = d[0, j + 1]
    for mask in range(1, 1 << m):
        for j in range(m):
            if not mask >> j & 1 or mask == 1 << j:
                continue
            prev = cost[mask ^ (1 << j)] + d[1:, j + 1]
            parent[mask, j] = i = int(np.argmin(prev))
            cost[mask, j] = prev[i]
    mask = (1 << m) - 1
    j = int(np.argmin(cost[mask] + d[1:, 0]))
    tour = []
    while mask:
        tour.append(j + 1)
        j, mask = parent[mask, j], mask ^ (1 << j)
    return [0] + tour[::-1]


def two_opt(c, tour):
    tour = list(tour)
    improved = True
    while improved:
        improved = False
        for i, j in itertools.combinations(range(1, len(tour)), 2):
            new = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
            if tour_length(c, new) < tour_length(c, tour) - 1e-12:
                tour, improved = new, True
    return tour


def reference_tour(c):
    """Optimum exact si n <= 13, sinon meilleur 2-opt sur plusieurs départs (quasi-optimal)."""
    if len(c) <= 13:
        return held_karp(c)
    rng = np.random.default_rng(0)
    starts = [nearest_neighbour(c)] + [[0] + list(1 + rng.permutation(len(c) - 1)) for _ in range(5)]
    return min((two_opt(c, s) for s in starts), key=lambda t: tour_length(c, t))


def random_tour(c, rng):
    return [0] + list(1 + rng.permutation(len(c) - 1))
