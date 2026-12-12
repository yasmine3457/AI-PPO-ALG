"""Produit toutes les figures (figures/) et tous les tableaux (tables/) du rapport à partir de results/.

    python make_figures.py            # après experiments.py
    python make_figures.py --quick    # après experiments.py --quick
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baselines import instances, nearest_neighbour, reference_tour, random_tour, tour_length, VAL_SEED, TEST_SEED
from experiments import REPR, HP, load

BLUE, AQUA, YELLOW, VIOLET, GREY, INK = "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#8a8984", "#2b2b29"
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 180, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "axes.axisbelow": True, "lines.linewidth": 2,
                     "legend.frameon": False})
STYLE = {"raw": BLUE, "rel": AQUA, "rank": YELLOW, "rank+": VIOLET}


def references(root, n, split):
    """Longueurs des références sur la validation ou le test (mises en cache)."""
    path = f"{root}/reference_n{n}_{split}.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    data = instances(n, VAL_SEED if split == "val" else TEST_SEED)
    rng = np.random.default_rng(1)
    tours = {"random": [random_tour(c, rng) for c in data],
             "nn": [nearest_neighbour(c) for c in data],
             "opt": [reference_tour(c) for c in data]}
    out = {k: [tour_length(c, t) for c, t in zip(data, ts)] for k, ts in tours.items()}
    out["opt_tours"] = [[int(i) for i in t] for t in tours["opt"]]
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def curve(ax, runs, color, label, ls="-"):
    x = runs[0]["val_steps"]
    y = np.array([r["val_scores"] for r in runs])
    ax.plot(x, y.mean(0), color=color, ls=ls, label=label)
    ax.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=color, alpha=0.13, lw=0)


def ref_lines(ax, ref):
    ax.axhline(np.mean(ref["nn"]), color=INK, ls=":", lw=1.4, label="Plus proche voisin")
    ax.axhline(np.mean(ref["opt"]), color=GREY, ls="-.", lw=1.2, label="Optimum")


def row(label, runs, val_ref, test_ref):
    """Une ligne de tableau : toutes les métriques agrégées sur les graines."""
    nn, opt = np.array(test_ref["nn"]), np.array(test_ref["opt"])
    test = np.array([r["test_lengths"] for r in runs])          # graines x instances
    means = test.mean(1)
    target = np.mean(val_ref["nn"]) - 0.01                      # faire MIEUX que PPV, pas l'imiter
    reach = [next((s for s, v in zip(r["val_steps"], r["val_scores"]) if v < target), None) for r in runs]
    ok = [s for s in reach if s is not None]
    # instabilité : plus forte dégradation de la validation après le meilleur score déjà atteint
    drops = [np.max(np.array(r["val_scores"]) - np.minimum.accumulate(r["val_scores"])) for r in runs]
    return {"Configuration": label,
            "Longueur test": means.mean(), "Écart-type (graines)": means.std(ddof=1),
            "Gain vs PPV (%)": 100 * (1 - means.mean() / nn.mean()),
            "Écart à l'optimum (%)": 100 * (means.mean() / opt.mean() - 1),
            "Instances meilleures que PPV (%)": 100 * np.mean(test < nn - 1e-6),
            "Instances pires que PPV (%)": 100 * np.mean(test > nn + 1e-6),
            "Graines battant PPV": f"{len(ok)}/{len(runs)}",
            "Pas médians pour battre PPV": int(np.median(ok)) if ok else None,
            "Pire régression": float(np.mean(drops))}


def save_table(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(f"tables/{name}.csv", index=False, float_format="%.4f")
    with open(f"tables/{name}.md", "w") as f:
        f.write("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n")
        for r in df.itertuples(index=False):
            f.write("| " + " | ".join("-" if v is None or (isinstance(v, float) and np.isnan(v))
                                      else f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |\n")
    return df


def bars(df, ref, name, title, colors):
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(df) + 1.4))
    y = np.arange(len(df))[::-1]
    ax.barh(y, df["Longueur test"], xerr=df["Écart-type (graines)"], color=colors, height=0.65,
            error_kw=dict(ecolor=INK, capsize=3, lw=1))
    for yi, v, s in zip(y, df["Longueur test"], df["Écart-type (graines)"]):
        ax.text(v + s + 0.04, yi, f"{v:.3f}", va="center", fontsize=9, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_yticks(y, df["Configuration"])
    ax.axvline(np.mean(ref["nn"]), color=INK, ls=":", label=f"Plus proche voisin ({np.mean(ref['nn']):.3f})")
    ax.axvline(np.mean(ref["opt"]), color=GREY, ls="-.", label=f"Optimum ({np.mean(ref['opt']):.3f})")
    ax.set_xlim(0, (df["Longueur test"] + df["Écart-type (graines)"]).max() * 1.12)
    ax.set_xlabel("Longueur moyenne sur le test (plus court = mieux)")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.7 / (0.45 * len(df) + 0.4)), ncol=2)
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)


def draw_tour(ax, c, tour, title, color):
    p = c[list(tour) + [tour[0]]]
    ax.plot(p[:, 0], p[:, 1], color=color)
    ax.scatter(c[:, 0], c[:, 1], s=28, color=INK, zorder=3)
    ax.scatter(*c[0], s=110, marker="s", color="#e34948", zorder=4)
    ax.set_title(f"{title} : {tour_length(c, tour):.3f}", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    root = "results_quick" if a.quick else "results"
    with open(f"{root}/selection.json") as f:
        sel = json.load(f)
    seeds = sel["seeds"]
    os.makedirs("figures", exist_ok=True)
    os.makedirs("tables", exist_ok=True)
    val, test = references(root, 10, "val"), references(root, 10, "test")

    # ---- A : représentation
    runs = {n: load(f"{root}/repr", n, seeds) for n in REPR}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for n, (label, k) in REPR.items():
        curve(ax, runs[n], STYLE[k["features"]], label, "--" if k["reward_mode"] == "step" else "-")
    ref_lines(ax, val)
    ax.set_xlabel("Pas d'environnement")
    ax.set_ylabel("Longueur moyenne (validation)")
    ax.set_title("A. Représentation et récompense (moyenne ± écart-type, graines)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
    fig.savefig("figures/fig1_representation_courbes.png")
    plt.close(fig)
    df = save_table([row(l, runs[n], val, test) for n, (l, _) in REPR.items()], "tableau1_representation")
    bars(df, test, "fig2_representation_test", "A. Résultats sur le test",
         [STYLE[k["features"]] for _, k in REPR.values()])

    # ---- B et C : hyperparamètres
    names = ["base", *HP, "combo"]
    labels = {"base": "Base (défaut SB3)", **{n: l for n, (l, _) in HP.items()},
              "combo": "Combinaison retenue"}
    hp = {n: load(f"{root}/hp", n, seeds) for n in names}
    groups = [("gamma", ["gamma1", "gamma09"]), ("lambda GAE", ["lambda05", "lambda1"]),
              ("Taille du rollout", ["rollout512", "rollout8192"]), ("Taux d'apprentissage", ["lr1e-3", "lr1e-4"]),
              ("Batch, entropie, clip", ["batch256", "ent001", "clip01"]), ("Combinaison", ["combo"])]
    fig, axes = plt.subplots(3, 2, figsize=(9, 9.5), sharex=True, sharey=True)
    for ax, (title, members) in zip(axes.flat, groups):
        curve(ax, hp["base"], GREY, "Base")
        for name, color in zip(members, [BLUE, AQUA, YELLOW]):
            curve(ax, hp[name], color, labels[name])
        ax.axhline(np.mean(val["nn"]), color=INK, ls=":", lw=1.4, label="PPV")
        ax.set_title(title, loc="left")
        ax.legend(fontsize=8.5)
    low = np.mean(val["opt"])
    axes[0, 0].set_ylim(low + 0.05, np.mean(val["nn"]) + 0.55)
    for ax in axes[-1]:
        ax.set_xlabel("Pas d'environnement")
    for ax in axes[:, 0]:
        ax.set_ylabel("Longueur (validation)")
    fig.suptitle("B/C. Un hyperparamètre à la fois, récompense finale (axe zoomé ; lambda = 0.5 est hors cadre)", y=0.93)
    fig.savefig("figures/fig3_hyperparametres_courbes.png")
    plt.close(fig)
    df = save_table([row(labels[n], hp[n], val, test) for n in names], "tableau2_hyperparametres")
    bars(df, test, "fig4_hyperparametres_test", "B/C. Résultats sur le test",
         [GREY] + [BLUE] * len(HP) + [VIOLET])

    # ---- D : 20 villes
    val20, test20 = references(root, 20, "val"), references(root, 20, "test")
    cfg = {"default": ("Récompense finale, défaut", BLUE), "combo": ("Récompense finale, combinaison", VIOLET),
           "step": ("Récompense par étape, défaut", AQUA)}
    big = {n: load(f"{root}/n20", n, seeds) for n in cfg}
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for n, (label, color) in cfg.items():
        curve(ax, big[n], color, label)
    ref_lines(ax, val20)
    ax.set_ylim(np.mean(val20["opt"]) - 0.1, np.mean(val20["nn"]) + 1.2)
    ax.set_xlabel("Pas d'environnement")
    ax.set_ylabel("Longueur moyenne (validation)")
    ax.set_title("D. Passage à 20 villes (axe zoomé)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
    fig.savefig("figures/fig5_20villes.png")
    plt.close(fig)
    save_table([row(l, big[n], val20, test20) for n, (l, _) in cfg.items()], "tableau3_20villes")

    refs = [{"Villes": n, **{lab: np.mean(r[k]) for k, lab in
             [("random", "Hasard"), ("nn", "Plus proche voisin"), ("opt", "Optimum / quasi-optimum")]}}
            for n, r in [(10, test), (20, test20)]]
    save_table(refs, "tableau0_references")

    # ---- E : contrôle avec 8 fois plus de pas
    long = {n: load(f"{root}/long", n, seeds[:3]) for n in ("raw_final", "raw_step")}
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    curve(ax, long["raw_final"], BLUE, "Brut, récompense finale")
    curve(ax, long["raw_step"], AQUA, "Brut, récompense par étape")
    ref_lines(ax, val)
    ax.set_xlabel("Pas d'environnement")
    ax.set_ylabel("Longueur moyenne (validation)")
    ax.set_title("E. État brut avec 8 fois plus de pas (3 graines)", loc="left")
    ax.legend(ncol=2, fontsize=9)
    fig.savefig("figures/fig8_etat_brut_long.png")
    plt.close(fig)
    save_table([row(REPR[n][0], long[n], val, test) for n in long], "tableau4_etat_brut_long")

    # ---- exemples et cas d'échec (graine 0 de la combinaison)
    best = hp["combo"][0]
    data = instances(10, TEST_SEED)
    ppo, nn = np.array(best["test_lengths"]), np.array(test["nn"])
    cases = [("Meilleur gain sur PPV", int(np.argmin(ppo - nn))), ("Cas d'échec", int(np.argmax(ppo - nn)))]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4))
    for axr, (title, i) in zip(axes, cases):
        draw_tour(axr[0], data[i], nearest_neighbour(data[i]), "PPV", GREY)
        draw_tour(axr[1], data[i], best["test_tours"][i], "PPO", VIOLET)
        draw_tour(axr[2], data[i], test["opt_tours"][i], "Optimum", AQUA)
        axr[0].set_ylabel(f"{title} (instance {i})")
    fig.suptitle("Exemples de tournées sur le test (carré rouge = départ)")
    fig.savefig("figures/fig6_tournees.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(nn, ppo, s=22, color=VIOLET, alpha=0.75)
    lim = [min(nn.min(), ppo.min()) - 0.1, max(nn.max(), ppo.max()) + 0.1]
    ax.plot(lim, lim, color=INK, lw=1, ls=":")
    ax.set(xlim=lim, ylim=lim, xlabel="Plus proche voisin", ylabel="PPO (combinaison, graine 0)",
           title="Instance par instance (sous la diagonale : PPO gagne)")
    ax.set_aspect("equal")
    fig.savefig("figures/fig7_par_instance.png")
    plt.close(fig)
    print("Figures dans figures/, tableaux dans tables/")


if __name__ == "__main__":
    main()
