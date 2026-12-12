"""Génère report/rapport.docx à partir de tables/ et figures/ (lancer make_figures.py avant).

Les tableaux et figures sont relus à chaque exécution ; le texte d'analyse décrit les résultats
de la campagne complète fournie dans results/ et doit être mis à jour s'ils changent.
"""
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2)
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10.5)
for s in ("Heading 1", "Heading 2", "Title"):
    doc.styles[s].font.name = "Calibri"
    doc.styles[s].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

H1, H2, P = lambda t: doc.add_heading(t, 1), lambda t: doc.add_heading(t, 2), doc.add_paragraph


def bullets(*items):
    for t in items:
        doc.add_paragraph(t, style="List Bullet")


def table(rows, widths=None, size=9):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]), style="Light Grid Accent 1")
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            cell = t.cell(i, j)
            cell.text = str(v)
            cell.paragraphs[0].paragraph_format.space_after = 0
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(size)
            if widths:
                cell.width = Cm(widths[j])
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    t.rows[0]._tr.get_or_add_trPr().append(header)
    P("")


def results(name):
    """Tableau de résultats compact construit à partir de tables/<name>.csv."""
    df = pd.read_csv(f"tables/{name}.csv")
    rows = [["Configuration", "Test (moy. ± é.-t.)", "Gain vs PPV", "Écart optimum",
             "Inst. mieux / pires", "Graines < PPV", "Pas médians", "Régression"]]
    for _, r in df.iterrows():
        steps = r["Pas médians pour battre PPV"]
        rows.append([r["Configuration"], f"{r['Longueur test']:.3f} ± {r['Écart-type (graines)']:.3f}",
                     f"{r['Gain vs PPV (%)']:+.1f} %", f"{r['Écart à l\'optimum (%)']:.1f} %",
                     f"{r['Instances meilleures que PPV (%)']:.0f} / {r['Instances pires que PPV (%)']:.0f} %",
                     r["Graines battant PPV"], "-" if pd.isna(steps) else f"{int(steps)}",
                     f"{r['Pire régression']:.3f}"])
    table(rows, [4.2, 2.7, 1.6, 1.6, 2.0, 1.5, 1.6, 1.6], 8)


def figure(name, caption, width=16):
    doc.add_picture(f"figures/{name}.png", width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    c = P(caption)
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.runs[0].italic = True
    c.runs[0].font.size = Pt(9)


doc.add_heading("Sujet 4 : optimiser PPO pour le TSP avec récompense en fin de tournée", 0)
P("Groupe : [Noms des 5 étudiants à compléter]        Module / enseignant : [à compléter]")

H1("Résumé")
P("Avec les réglages par défaut et un état brut, PPO ne fait pas mieux que le hasard sur le TSP à 10 villes "
  "(5,210 contre 5,154). En changeant d'abord la représentation (action = rang parmi les villes les plus proches, "
  "avec une information d'anticipation), il descend à 3,126, sous le plus proche voisin (3,241 ; optimum 2,906). "
  "Le réglage des hyperparamètres apporte ensuite environ 1 %. À 20 villes, la récompense finale devient un "
  "handicap net et les réglages choisis sur 10 villes ne se transfèrent pas.")

H1("1. Problématique")
P("Question du sujet : comment régler PPO pour qu'il apprenne de façon stable et rapide quand la qualité d'une "
  "tournée n'est connue qu'à la fin ?")
P("Hypothèse testable : avec une récompense uniquement finale, PPO peut battre l'heuristique du plus proche voisin "
  "(PPV) en moins de 62 000 pas sur 10 villes, à condition d'adapter la représentation et la propagation du crédit. "
  "Nous la découpons en quatre sous-hypothèses :")
bullets("H1 (représentation) : un état relatif et une action exprimée par rang réduisent fortement la longueur par rapport à l'état brut.",
        "H2 (récompense) : à retour total égal, une récompense par étape accélère et stabilise l'apprentissage.",
        "H3 (crédit) : avec une récompense finale, un lambda GAE proche de 1 est nécessaire ; gamma joue aussi un rôle.",
        "H4 (hyperparamètres) : un réglage des autres hyperparamètres améliore nettement les valeurs par défaut.")
P("Métrique principale : longueur moyenne des tournées sur 100 instances de test fixes (plus court = mieux). "
  "Métriques secondaires : nombre de pas pour passer sous le PPV (rapidité), écart-type entre graines et pire "
  "régression de la courbe de validation (stabilité).")

H1("2. Modélisation")
P("Une instance contient n villes tirées uniformément dans le carré unité. Un épisode part de la ville 0, choisit "
  "une ville à chaque décision (n - 1 décisions), puis revient automatiquement au départ. Les villes déjà visitées "
  "sont interdites par un masque d'actions (MaskablePPO) : aucune pénalité artificielle n'est nécessaire.")
H2("2.1 État et action (n villes)")
table([["Variante", "État observé", "Dim. (n = 10)", "Action"],
       ["Brut", "coordonnées, villes visitées, ville courante", "40", "indice de ville"],
       ["Relatif", "par ville : position, position relative, distance, visitée, courante, départ", "80", "indice de ville"],
       ["Rang", "villes restantes triées par distance : distance, position relative, distance au départ, validité ; fraction visitée", "46", "rang k (0 = la plus proche)"],
       ["Rang + anticipation", "Rang + distance à la plus proche voisine restante et distance moyenne aux autres", "64", "rang k"]],
      [3, 8.5, 2, 3])
P("Justification : avec un indice de ville, le réseau doit découvrir seul la géométrie et l'invariance à la "
  "numérotation. Le tri par distance rend la décision indépendante de la numérotation. L'anticipation permet "
  "d'éviter de laisser une ville isolée, ce que le PPV ne voit pas. Attention : l'action 0 reproduit exactement le "
  "PPV ; cette représentation donne donc à l'agent une connaissance experte, et son apport propre se mesure par "
  "ce qu'il gagne au-delà du PPV.")
H2("2.2 Récompense")
bullets("Finale (cadre du sujet) : 0 à chaque étape, puis -L (longueur totale de la tournée) à la dernière décision.",
        "Par étape (comparaison) : -distance parcourue à chaque décision, retour au départ inclus dans la dernière.")
P("Sans actualisation, les deux ont le même retour -L. Avec gamma < 1 et une récompense par étape, les distances "
  "tardives pèsent moins, ce qui favorise un peu les choix gloutons.")

H1("3. Organisation")
P("Proposition à adapter à la répartition réelle du groupe.")
table([["Rôle", "Étudiant", "Responsabilités"],
       ["Environnement", "Étudiant 1", "tsp_env.py, masque d'actions, tests"],
       ["Références et évaluation", "Étudiant 2", "PPV, optimum, jeux fixes, métriques"],
       ["Algorithme", "Étudiant 3", "train.py, MaskablePPO, reproductibilité"],
       ["Expériences", "Étudiant 4", "experiments.py, campagne, figures"],
       ["Rapport et analyse", "Étudiant 5", "rédaction, relecture, README"]], [4.5, 3, 9])
table([["Jour", "Travail", "Livrable"],
       ["1", "Lecture du sujet, hypothèses, environnement", "environnement testé"],
       ["2", "Références (hasard, PPV, optimum), premier PPO", "premier résultat"],
       ["3", "Étude A : représentation et récompense", "tableau 1"],
       ["4", "Étude B : hyperparamètres", "tableau 2"],
       ["5", "Étude C, D et E : combinaison, 20 villes, contrôle", "tableaux 3 et 4"],
       ["6", "Analyse, figures, rédaction", "rapport"],
       ["7", "Relecture, test d'installation à neuf, rendu", "dépôt final"]], [1.5, 10, 5])

H1("4. Choix techniques")
P("Python, Gymnasium, PyTorch (CPU), Stable-Baselines3 et sb3-contrib (MaskablePPO). PPO est un acteur-critique "
  "on-policy dont l'objectif borné (clipping) limite la taille des mises à jour. Réseaux acteur et critique : "
  "deux couches de 64 neurones, tanh (MlpPolicy par défaut). 8 environnements en parallèle.")
table([["Hyperparamètre", "Défaut", "Valeurs testées"],
       ["Taux d'apprentissage", "3e-4", "1e-4, 1e-3"], ["Rollout (pas par mise à jour)", "2048", "512, 8192"],
       ["Taille de batch", "64", "256"], ["Époques par mise à jour", "10", "-"],
       ["gamma", "0,99", "0,9 ; 1"], ["lambda GAE", "0,95", "0,5 ; 1"],
       ["clip_range", "0,2", "0,1"], ["Coefficient d'entropie", "0", "0,01"]], [6, 3, 5])
H2("4.1 Protocole")
bullets("Instances d'entraînement : nouvelles à chaque épisode. Validation : 100 instances (graine 777). Test : 100 instances (graine 12345).",
        "5 graines d'entraînement (0 à 4) par configuration ; 61 440 pas à 10 villes, 122 880 à 20 villes.",
        "Choix de la représentation et des hyperparamètres sur la validation uniquement (moyenne des 3 dernières évaluations).",
        "Évaluation déterministe (action la plus probable).",
        "Références : hasard, PPV depuis la ville 0, optimum exact par programmation dynamique (10 villes) ; "
        "à 20 villes, 2-opt à plusieurs départs (quasi-optimum).")

H1("5. Expériences et résultats")
refs = pd.read_csv("tables/tableau0_references.csv")
table([list(refs.columns)] + [[int(r.iloc[0])] + [f"{v:.3f}" for v in r.iloc[1:]] for _, r in refs.iterrows()])
P("Lecture des tableaux : « Inst. mieux / pires » compare instance par instance avec le PPV ; « Graines < PPV » "
  "compte les graines dont la validation descend au moins 0,01 sous le PPV ; « Pas médians » est calculé sur ces "
  "seules graines ; « Régression » est la plus forte remontée de la courbe après son meilleur point. La ligne du "
  "PPV sur les courbes est calculée sur la validation et diffère donc légèrement de sa valeur sur le test.")
H2("5.1 Étude A : représentation et récompense")
results("tableau1_representation")
figure("fig1_representation_courbes", "Figure 1. Courbes de validation (bande : ± 1 écart-type entre graines).", 15)
figure("fig2_representation_test", "Figure 2. Longueur moyenne sur le test.", 15)
H2("5.2 Études B et C : hyperparamètres (récompense finale, rang + anticipation)")
results("tableau2_hyperparametres")
figure("fig3_hyperparametres_courbes", "Figure 3. Effet de chaque hyperparamètre sur la courbe de validation.", 16)
figure("fig4_hyperparametres_test", "Figure 4. Résultats sur le test.", 15)
P("La combinaison retenue (lr = 1e-3, clip = 0,1) réunit, pour chaque hyperparamètre, la valeur qui battait la base "
  "en validation.")
H2("5.3 Étude D : 20 villes")
results("tableau3_20villes")
figure("fig5_20villes", "Figure 5. Courbes de validation à 20 villes.", 14)
H2("5.4 Étude E : contrôle sur l'état brut (8 fois plus de pas, 3 graines)")
results("tableau4_etat_brut_long")
figure("fig8_etat_brut_long", "Figure 6. L'état brut apprend, mais lentement.", 14)

H1("6. Analyse")
H2("6.1 Hypothèses")
table([["Hypothèse", "Verdict", "Preuve"],
       ["H1 représentation", "Validée", "5,210 (brut) → 3,661 (relatif) → 3,175 (rang) → 3,126 (rang + anticipation)."],
       ["H2 récompense par étape", "Validée à 20 villes, faible à 10", "10 villes : 3,102 contre 3,126. 20 villes : 4,297 contre 4,420, 5/5 graines sous le PPV contre 3/5."],
       ["H3 lambda GAE", "Validée en partie", "lambda = 0,5 : 3,801 et régression de 0,822. lambda = 1 proche de 0,95."],
       ["H3 gamma", "Non validée", "0,9 ; 0,99 et 1 donnent 3,128 ; 3,126 et 3,121."],
       ["H4 hyperparamètres", "Non validée (gain faible)", "Meilleur réglage 3,095 contre 3,126 par défaut, soit 1 %."]],
      [3.7, 3.3, 9.5])
P("L'hypothèse principale est validée à 10 villes. À 20 villes avec récompense finale et réglages par défaut, "
  "l'agent ne fait en moyenne pas mieux que le PPV (4,420 contre 4,390) après 122 880 pas.")
H2("6.2 Interprétation")
bullets("La représentation compte bien plus que les hyperparamètres. Avec l'état brut, même 8 fois plus de pas ne donnent que 4,298.",
        "lambda faible : le signal n'arrive qu'à la fin ; avec lambda = 0,5 le poids d'une erreur future décroît vite et les premières "
        "décisions reçoivent peu d'information, le critique devant tout porter.",
        "gamma : avec une récompense finale et des épisodes de longueur fixe, actualiser multiplie le retour d'un état donné par "
        "la même constante quelle que soit l'action, donc le classement des tournées ne change pas.",
        "Récompense par étape : elle donne un signal local à chaque décision ; l'avantage grandit avec la longueur de l'épisode.",
        "Stabilité : un rollout de 8192 donne la plus petite régression (0,005) parmi les réglages qui apprennent au-delà du PPV.")
H2("6.3 Cas d'échec")
bullets("lr = 1e-4 et batch = 256 : les 5 graines finissent exactement à 3,241 sans aucune instance différente du PPV. "
        "La politique s'est figée sur « toujours le rang 0 ». L'écart-type nul n'est donc pas un bon signe de stabilité. "
        "Notre interprétation (non testée) : des mises à jour trop petites ou trop peu nombreuses pour sortir de cette solution.",
        "rollout = 512 : plateau près du PPV (3,227), probablement à cause d'estimations d'avantage trop bruitées.",
        "La combinaison n'est pas meilleure que clip = 0,1 seul (3,099 contre 3,095) et varie plus entre graines.",
        "À 20 villes, la combinaison est la plus mauvaise (4,518 contre 4,420 par défaut) : les réglages ne se transfèrent pas. "
        "Nous n'avons pas isolé lequel des deux en est la cause.",
        "Instance par instance, l'agent reste parfois moins bon que le PPV (figure 7) : il saute une voisine et doit y revenir par une longue arête qui croise la tournée.")
figure("fig6_tournees", "Figure 7. Meilleur et pire cas face au PPV (combinaison, graine 0).", 15)
figure("fig7_par_instance", "Figure 8. Comparaison instance par instance avec le PPV.", 9)
H2("6.4 Limites")
bullets("La représentation par rang intègre l'heuristique du PPV : les résultats ne disent pas que PPO découvre seul le routage.",
        "5 graines, sans test statistique : les écarts de moins de 0,03 entre les meilleurs réglages ne sont pas établis.",
        "Un hyperparamètre à la fois : les interactions sont ignorées.",
        "Instances uniformes uniquement, au plus 20 villes ; le réseau dépend de n et doit être réentraîné pour chaque taille.",
        "Budgets courts : des courbes descendent encore à la fin de l'entraînement.")

H1("7. Conclusion")
P("Quand la qualité n'est connue qu'à la fin, nos résultats suggèrent cet ordre de priorité : (1) choisir une "
  "représentation adaptée ; (2) garder lambda GAE proche de 1 ; (3) utiliser une récompense par étape si le problème "
  "le permet, surtout quand les épisodes s'allongent ; (4) affiner ensuite clip, taux d'apprentissage et rollout, "
  "pour un gain modeste, à revalider à chaque taille.")
P("Avec plus de temps : un réseau à attention indépendant de n, plus de graines et un test statistique, un plan "
  "d'expériences croisant les hyperparamètres, des instances groupées, et un 2-opt appliqué après la politique.")

doc.save("report/rapport.docx")
print("report/rapport.docx écrit")
