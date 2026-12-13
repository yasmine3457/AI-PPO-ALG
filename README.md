# Sujet 4 : PPO sur le TSP avec récompense en fin de tournée

Comment régler PPO pour qu'il apprenne de façon stable et rapide quand la qualité d'une tournée
n'est connue qu'à la fin ? Rapport : `report/rapport.pdf` (version modifiable : `report/rapport.docx`).

## Installation (Python 3.10 ou plus, sans GPU)

    python -m venv venv
    source venv/bin/activate          # Windows : venv\Scripts\activate
    pip install -r requirements.txt

## Relancer

    python make_figures.py            # figures et tableaux à partir des résultats fournis (rapide)
    python make_report.py             # régénère report/rapport.docx
    python experiments.py             # campagne complète (environ 1 h sur 2 cœurs)
    python train.py --features rank+ --seed 0        # un seul entraînement (environ 40 s)
    python experiments.py --quick && python make_figures.py --quick   # test du pipeline

Le dossier `results/` est fourni : `experiments.py` saute tout run déjà présent.
**Pour tout recalculer, supprimer d'abord `results/`.** Après `make_figures.py --quick`, relancer
`python make_figures.py` pour retrouver les figures du rapport.

## Époques et taille des batchs (`run_epochs.py`)

    python run_epochs.py --jobs 2     # 30 entraînements de 100 000 pas
    python run_epochs.py --quick      # test rapide

Compare 3, 10 et 30 époques, puis des batchs de 32, 64 et 256, avec les deux récompenses et 3 graines.
La référence est 10 époques et batch 64. Ce script est autonome : il porte sur **20 villes**, avec son
propre environnement (instances de test : graine 1234), et non sur celui de `tsp_env.py`.
Sorties : `results_epochs/` (un dossier par run et `epochs_recap.csv`), `figures/fig_epochs.png` et
`figures/fig_batch.png`. Les runs déjà terminés sont ignorés.

## Fichiers

| Fichier | Rôle |
|---|---|
| `tsp_env.py` | environnement Gymnasium (état, action, récompense, masque) |
| `baselines.py` | instances fixes, hasard, plus proche voisin, optimum (Held-Karp), 2-opt |
| `train.py` | un entraînement MaskablePPO + évaluation |
| `experiments.py` | toutes les études (A à E), 5 graines, reprise automatique |
| `run_epochs.py` | tests du nombre d'époques et de la taille des batchs (20 villes, 3 graines) |
| `make_figures.py` | `figures/` et `tables/` |
| `make_report.py` | rapport Word |
| `results/` | un fichier JSON par run (courbes, longueurs et tournées de test) |
| `results_epochs/` | sorties de `run_epochs.py` |

## Reproductibilité
Graines d'entraînement 0 à 4, validation 777, test 12345, un thread PyTorch par run.
(`run_epochs.py` : graines 0 à 2, test 1234.)
Un run relancé sur la même machine redonne les mêmes longueurs ; de petits écarts sont possibles
avec d'autres versions ou un autre processeur.

Versions utilisées : Python 3.13.18, PyTorch 2.15.0, Stable-Baselines3 2.9.2, sb3-contrib 2.9.2, Gymnasium 1.4.0, NumPy 2.5.3.
