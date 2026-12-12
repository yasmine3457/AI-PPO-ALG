| Configuration | Longueur test | Écart-type (graines) | Gain vs PPV (%) | Écart à l'optimum (%) | Instances meilleures que PPV (%) | Instances pires que PPV (%) | Graines battant PPV | Pas médians pour battre PPV | Pire régression |
|---|---|---|---|---|---|---|---|---|---|
| Brut, récompense finale (PPO défaut) | 5.210 | 0.088 | -60.735 | 79.300 | 0.200 | 99.800 | 0/5 | - | 0.179 |
| Brut, récompense par étape | 5.158 | 0.063 | -59.138 | 77.519 | 0.600 | 99.400 | 0/5 | - | 0.178 |
| État relatif, finale | 3.661 | 0.036 | -12.968 | 26.016 | 16.800 | 82.600 | 0/5 | - | 0.022 |
| Action = rang, finale | 3.175 | 0.009 | 2.041 | 9.274 | 38.600 | 23.200 | 5/5 | 24576.000 | 0.017 |
| Rang + anticipation, finale | 3.126 | 0.011 | 3.549 | 7.591 | 45.000 | 13.000 | 5/5 | 20480.000 | 0.011 |
| Rang + anticipation, par étape | 3.102 | 0.014 | 4.291 | 6.763 | 54.200 | 14.000 | 5/5 | 16384.000 | 0.017 |
