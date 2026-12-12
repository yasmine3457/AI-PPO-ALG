"""Lance toutes les expériences du rapport (5 graines par configuration, reprise automatique).

    python experiments.py              # tout (~30-60 min sur 2 cœurs)
    python experiments.py --quick      # test du pipeline (2 graines, 8 192 pas)

Étapes : A repr  : représentation de l'état / action et forme de la récompense (PPO par défaut)
         B hp    : un hyperparamètre à la fois, récompense FINALE, meilleure représentation de A
         C combo : combinaison des réglages qui améliorent la validation
         D n20   : passage à l'échelle (20 villes)
         E long  : contrôle, état brut avec 8 fois plus de pas (3 graines)
Tous les choix sont faits sur la VALIDATION ; le test ne sert qu'aux chiffres rapportés.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import numpy as np

SEEDS = [0, 1, 2, 3, 4]

REPR = {
    "raw_final":   ("Brut, récompense finale (PPO défaut)", dict(features="raw",   reward_mode="final")),
    "raw_step":    ("Brut, récompense par étape",           dict(features="raw",   reward_mode="step")),
    "rel_final":   ("État relatif, finale",                 dict(features="rel",   reward_mode="final")),
    "rank_final":  ("Action = rang, finale",                dict(features="rank",  reward_mode="final")),
    "plus_final":  ("Rang + anticipation, finale",          dict(features="rank+", reward_mode="final")),
    "plus_step":   ("Rang + anticipation, par étape",       dict(features="rank+", reward_mode="step")),
}

HP = {
    "gamma1":      ("gamma = 1",           dict(gamma=1.0)),
    "gamma09":     ("gamma = 0.9",         dict(gamma=0.9)),
    "lambda05":    ("lambda GAE = 0.5",    dict(gae_lambda=0.5)),
    "lambda1":     ("lambda GAE = 1",      dict(gae_lambda=1.0)),
    "rollout512":  ("rollout = 512",       dict(rollout=512)),
    "rollout8192": ("rollout = 8192",      dict(rollout=8192)),
    "batch256":    ("batch = 256",         dict(batch_size=256)),
    "lr1e-3":      ("lr = 1e-3",           dict(learning_rate=1e-3)),
    "lr1e-4":      ("lr = 1e-4",           dict(learning_rate=1e-4)),
    "ent001":      ("entropie = 0.01",     dict(ent_coef=0.01)),
    "clip01":      ("clip = 0.1",          dict(clip_range=0.1)),
}


def _job(folder, name, seed, kwargs):
    from train import train
    result = train(seed=seed, **kwargs)
    path = os.path.join(folder, f"{name}__s{seed}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(result, f)
    os.replace(path + ".tmp", path)
    return result["test_mean"], result["seconds"]


def run(folder, configs, seeds, workers):
    """configs : {nom: kwargs de train()} ; les runs déjà présents sont ignorés."""
    os.makedirs(folder, exist_ok=True)
    jobs = [(n, s, k) for n, k in configs.items() for s in seeds
            if not os.path.exists(os.path.join(folder, f"{n}__s{s}.json"))]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(_job, folder, n, s, k): (n, s) for n, s, k in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            mean, sec = f.result()
            n, s = futures[f]
            print(f"[{i}/{len(jobs)}] {folder} {n} graine {s} : test={mean:.3f} ({sec:.0f} s)", flush=True)


def load(folder, name, seeds):
    out = []
    for s in seeds:
        with open(os.path.join(folder, f"{name}__s{s}.json")) as f:
            out.append(json.load(f))
    return out


def val_score(folder, name, seeds):
    """Critère de choix : moyenne des 3 dernières évaluations de validation (et donc pas le test)."""
    return float(np.mean([np.mean(r["val_scores"][-3:]) for r in load(folder, name, seeds)]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = p.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    root = "results_quick" if a.quick else "results"
    seeds = SEEDS[:2] if a.quick else SEEDS
    steps, steps20 = (8192, 8192) if a.quick else (61440, 122880)

    base = dict(n_cities=10, timesteps=steps)
    repr_dir = f"{root}/repr"
    run(repr_dir, {n: {**base, **k} for n, (_, k) in REPR.items()}, seeds, a.workers)

    # meilleure représentation À RÉCOMPENSE FINALE (cadre du sujet)
    finals = [n for n in REPR if REPR[n][1]["reward_mode"] == "final"]
    best = min(finals, key=lambda n: val_score(repr_dir, n, seeds))
    hp_base = {**base, **REPR[best][1]}
    hp_dir = f"{root}/hp"
    run(hp_dir, {"base": hp_base, **{n: {**hp_base, "hp": h} for n, (_, h) in HP.items()}}, seeds, a.workers)

    # combinaison : pour chaque hyperparamètre, la meilleure valeur si elle bat la base en validation
    ref = val_score(hp_dir, "base", seeds)
    chosen = {}
    for name, (_, h) in HP.items():
        (key, value), = h.items()
        score = val_score(hp_dir, name, seeds)
        if score < ref and score < chosen.get(key, (np.inf, None))[0]:
            chosen[key] = (score, value)
    combo = {k: v for k, (_, v) in chosen.items()}
    run(hp_dir, {"combo": {**hp_base, "hp": combo}}, seeds, a.workers)

    big = dict(n_cities=20, timesteps=steps20, features=REPR[best][1]["features"], every=8192)
    run(f"{root}/n20", {
        "default": {**big, "reward_mode": "final"},
        "combo":   {**big, "reward_mode": "final", "hp": combo},
        "step":    {**big, "reward_mode": "step"},
    }, seeds, a.workers)

    # E : contrôle -- l'état brut échoue-t-il seulement par manque de budget ? (8 fois plus de pas)
    long = dict(n_cities=10, timesteps=steps if a.quick else 8 * steps, every=32768)
    run(f"{root}/long", {n: {**long, **REPR[n][1]} for n in ("raw_final", "raw_step")}, seeds[:3], a.workers)

    with open(f"{root}/selection.json", "w") as f:
        json.dump(dict(best_repr=best, combo=combo, seeds=seeds, timesteps=steps,
                       timesteps20=steps20), f, indent=2)
    print("Terminé. Sélection :", best, combo)


if __name__ == "__main__":
    main()
