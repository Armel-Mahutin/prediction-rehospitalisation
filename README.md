# Prédire la réhospitalisation à 30 jours : trois modèles face au vrai risque

Ce projet compare trois modèles de prédiction du risque de réhospitalisation dans les 30 jours suivant une sortie d'hôpital. Les données sont **simulées** (6 000 séjours) à partir d'un vrai modèle de risque connu, avec des effets non linéaires et une interaction. Cela permet ce qu'aucune donnée réelle ne permet : comparer chaque modèle au **vrai risque** (le modèle « oracle »), donc savoir quelle part de la performance atteignable il capte. Analyse rapportée selon TRIPOD+AI.

Auteur : Armel Mahutin KANHONOU · [Portfolio](https://armel-mahutin.github.io) · ORCID [0009-0005-1764-1327](https://orcid.org/0009-0005-1764-1327)

## Données

Âge, sexe, durée de séjour, hospitalisations dans l'année, score de Charlson, diabète, insuffisance cardiaque, personne vivant seule, précarité, mode d'entrée. Taux de réhospitalisation : 27,5 %. Deux variables ont 5 % de valeurs manquantes (complètement au hasard). Le vrai risque de chaque séjour est enregistré à part (`vrai risque.csv`) et ne sert qu'à l'évaluation.

## Plan d'analyse (fixé avant de regarder le jeu de test)

1. **Taille d'échantillon vérifiée a priori** (critères de Riley et al., BMJ 2020) : au moins 1 634 séjours pour limiter le surajustement avec 20 paramètres, 307 pour estimer le risque moyen à ± 5 points. Apprentissage : 4 500 séjours.
2. **Jeu de test de 25 %** mis de côté dès le départ, stratifié sur l'issue.
3. **Trois modèles**, chacun dans un pipeline appris sur les seules données d'apprentissage :
   - M1 régression logistique, termes linéaires ;
   - M2 régression logistique avec splines cubiques sur l'âge et la durée de séjour (souplesse générique, sans utiliser la connaissance du vrai modèle) ;
   - M3 gradient boosting, hyperparamètres choisis par validation croisée interne.
4. **Choix du modèle en validation croisée**, sur l'apprentissage seulement, avec une règle annoncée : le plus simple, sauf si un plus complexe gagne au moins 0,01 d'AUC.
5. **Évaluation sur le test** : AUC, score de Brier standardisé, calibration (intercept, pente, rapport observé/attendu), IC 95 % par bootstrap (500 rééchantillonnages) ; différences d'AUC appariées ; courbe de décision ; comparaison à l'oracle.

## Résultats

En validation croisée, les splines gagnent 0,009 d'AUC et le boosting perd 0,001 : la règle retient **M1**.

| Modèle (jeu de test, 1 500 séjours) | AUC (IC 95 %) | Pente de calibration (IC 95 %) | Observé / attendu | Brier standardisé |
|---|---|---|---|---|
| **M1 Logistique linéaire (retenu)** | **0,709** (0,676 – 0,741) | 0,97 (0,79 – 1,15) | 1,00 | 0,116 |
| M2 Logistique avec splines | 0,718 (0,687 – 0,747) | 0,99 (0,83 – 1,16) | 0,99 | 0,128 |
| M3 Gradient boosting réglé | 0,697 (0,663 – 0,726) | 1,02 (0,85 – 1,20) | 1,00 | 0,104 |
| Oracle : vrai risque | 0,717 (0,685 – 0,747) | 1,05 (0,88 – 1,23) | 1,01 | 0,127 |

| Différence d'AUC, bootstrap apparié | Estimation (IC 95 %) |
|---|---|
| M2 moins M1 | +0,008 (−0,004 à +0,020) |
| M3 moins M1 | −0,013 (−0,026 à +0,003) |
| Oracle moins M1 | +0,008 (−0,004 à +0,020) |
| Oracle moins M2 | −0,001 (−0,006 à +0,006) |

![Discrimination, calibration et décision](1%20discrimination%20et%20calibration.png)

![Importance des variables](2%20importance%20des%20variables.png)

## Lecture

- **Une AUC de 0,72 est le plafond de ce problème, pas une faiblesse des modèles.** Même le vrai risque ne fait pas mieux : la réhospitalisation dépend en grande partie du hasard une fois les facteurs connus. Le modèle linéaire capte 96,5 % de la discrimination atteignable au-delà du hasard ; le modèle à splines l'atteint entièrement.
- **Le boosting, même réglé, ne fait pas mieux** qu'une régression logistique : il est plus complexe, moins interprétable et légèrement moins discriminant.
- **Les trois modèles sont bien calibrés** (pente proche de 1, observé/attendu de 1,00). Sur la courbe de décision, le bénéfice net de M1 et M2 se confond avec celui de l'oracle ; celui du boosting est un peu plus bas entre 20 % et 40 % de seuil.
- Ce qu'apprend la comparaison à l'oracle : sans elle, on aurait conclu que « les modèles sont modestes » ; avec elle, on sait qu'ils sont presque optimaux et que gagner davantage demanderait d'autres informations, pas un autre algorithme.

## Correction par rapport à la version précédente

La version précédente comparait la régression logistique à un boosting **non réglé**, ne chiffrait pas la calibration, n'utilisait pas le vrai risque, n'avait pas de courbe de décision et ne se relançait pas (chemins vers des dossiers absents). Ses conclusions tiennent toujours, mais elles reposent maintenant sur une comparaison équitable.

## Limites

- Données simulées : le but est de montrer la démarche d'évaluation, pas de produire un outil clinique.
- Pas de validation externe (autre établissement, autre période), indispensable avant tout usage réel.
- L'indice de calibration intégré (ICI, dans `performances.json`) est trop bruité ici pour départager les modèles : l'oracle lui-même obtient 0,009.

## Reproduire l'analyse

Depuis le dossier du projet (Python 3.11 ou plus) :

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python simuler.py
python modeliser.py
```

## Fichiers

```
simuler.py                 cohorte simulée et vrai risque
modeliser.py               taille d'échantillon, modèles, évaluation, figures
cohorte simulee.csv        données d'analyse
vrai risque.csv            vrai risque de chaque séjour (évaluation seulement)
performances.json          tous les résultats avec IC
*.png                      figures
```
