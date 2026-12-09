"""Prédire la réhospitalisation à 30 jours : comparaison rigoureuse de trois
modèles face au modèle « oracle » (le vrai risque, connu puisque les données
sont simulées).

Plan d'analyse fixé avant de regarder le jeu de test (TRIPOD+AI) :
- Jeu de test (25 %) mis de côté dès le départ, stratifié sur l'issue.
- Taille d'échantillon vérifiée a priori (critères de Riley et al., BMJ 2020).
- Trois modèles, tous dans un pipeline appris sur les seules données
  d'apprentissage (imputation, transformations, encodage) :
    M1 régression logistique, termes linéaires ;
    M2 régression logistique avec splines cubiques sur l'âge et la durée de séjour
       (souplesse générique, sans utiliser la connaissance du vrai modèle) ;
    M3 gradient boosting, hyperparamètres choisis par validation croisée interne.
- Choix du modèle par validation croisée sur l'apprentissage uniquement :
  le plus simple, sauf si un plus complexe gagne au moins 0,01 d'AUC.
- Évaluation finale sur le test : AUC, Brier et Brier standardisé, calibration
  (intercept, pente, rapport O/E, ICI), avec IC 95 % par bootstrap ; différences
  appariées entre modèles ; courbe de décision ; écart à l'oracle.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from sklearn.inspection import permutation_importance

SEED = 2026
B = 500
d = pd.read_csv("cohorte simulee.csv")
vrai = pd.read_csv("vrai risque.csv").set_index("sejour")["vrai_risque"]
y = d.pop("rehospit_30j")
sejour = d.pop("sejour")
NUM = ["age", "duree_sejour", "nb_hospit_an", "charlson"]
BIN = ["diabete", "insuffisance_cardiaque", "vit_seul", "precarite"]
CAT = ["sexe", "mode_entree"]

# --------------------------------------------------------- taille d'échantillon
# Riley et al. (BMJ 2020), critère 1 (rétrécissement attendu <= 10 %) avec un
# R2 de Cox-Snell anticipé prudent (15 % du maximum possible) et critère 3
# (précision du risque moyen à +/- 0,05).
prev = y.mean()
ln_l_null = prev * np.log(prev) + (1 - prev) * np.log(1 - prev)
r2cs = 0.15 * (1 - np.exp(2 * ln_l_null))
n_param = 20                                     # paramètres du modèle le plus riche (splines)
n_crit1 = n_param / ((0.9 - 1) * np.log(1 - r2cs / 0.9))
n_crit3 = (1.96 / 0.05) ** 2 * prev * (1 - prev)
taille = dict(prevalence=round(prev, 3), r2_cox_snell_anticipe=round(r2cs, 3), parametres=n_param,
              n_minimum_critere1=int(np.ceil(n_crit1)), n_minimum_critere3=int(np.ceil(n_crit3)),
              n_apprentissage=int(round(len(y) * 0.75)))

# ------------------------------------------------------------------ modèles
X_app, X_test, y_app, y_test, s_app, s_test = train_test_split(
    d, y, sejour, test_size=0.25, stratify=y, random_state=SEED)
p_oracle = vrai.loc[s_test].to_numpy()

cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="first"))])
lineaire = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("std", StandardScaler())]), NUM),
    ("bin", "passthrough", BIN), ("cat", cat, CAT)])
splines = ColumnTransformer([
    ("age", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sp", SplineTransformer(n_knots=4, degree=3, knots="quantile",
                                               extrapolation="linear"))]), ["age"]),
    ("duree", Pipeline([("imp", SimpleImputer(strategy="median")),
                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("sp", SplineTransformer(n_knots=4, degree=3, knots="quantile",
                                                 extrapolation="linear"))]), ["duree_sejour"]),
    ("comptes", Pipeline([("imp", SimpleImputer(strategy="median")), ("std", StandardScaler())]),
     ["nb_hospit_an", "charlson"]),
    ("bin", "passthrough", BIN), ("cat", cat, CAT)])
# Les comptes (hospitalisations, Charlson) gardent un terme linéaire : leurs
# quantiles se répètent trop pour placer des nœuds de spline.

gb = GridSearchCV(
    Pipeline([("prep", ColumnTransformer([("num", "passthrough", NUM), ("bin", "passthrough", BIN),
                                          ("cat", cat, CAT)])),
              ("m", HistGradientBoostingClassifier(learning_rate=0.05, l2_regularization=1.0,
                                                   min_samples_leaf=30, random_state=SEED))]),
    {"m__max_iter": [100, 300], "m__max_leaf_nodes": [7, 15]},
    scoring="neg_log_loss", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))

MODELES = {
    "M1 Logistique linéaire": Pipeline([("prep", lineaire), ("m", LogisticRegression(max_iter=2000))]),
    "M2 Logistique avec splines": Pipeline([("prep", splines), ("m", LogisticRegression(max_iter=2000))]),
    "M3 Gradient boosting (réglé)": gb,
}

# Choix du modèle par validation croisée sur l'apprentissage uniquement
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
auc_cv = {}
for nom, m in MODELES.items():
    p = cross_val_predict(m, X_app, y_app, cv=cv, method="predict_proba")[:, 1]
    auc_cv[nom] = round(float(roc_auc_score(y_app, p)), 4)
noms = list(MODELES)
retenu = noms[0]
for nom in noms[1:]:
    if auc_cv[nom] - auc_cv[retenu] >= 0.01:
        retenu = nom

# --------------------------------------------------------------- évaluation
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def mesures(yv, p):
    yv = np.asarray(yv)
    lp = logit(p)
    inter = sm.GLM(yv, np.ones(len(yv)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    pente = sm.GLM(yv, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    lisse = lowess(yv, p, frac=2 / 3, it=0, return_sorted=False)
    br = brier_score_loss(yv, p)
    return {"auc": roc_auc_score(yv, p), "brier": br,
            "brier_standardise": 1 - br / (yv.mean() * (1 - yv.mean())),
            "intercept_calibration": inter, "pente_calibration": pente,
            "observe_sur_attendu": yv.mean() / p.mean(), "ici": float(np.mean(np.abs(lisse - p)))}


yt = y_test.to_numpy()
proba = {}
for nom, m in MODELES.items():
    m.fit(X_app, y_app)
    proba[nom] = m.predict_proba(X_test)[:, 1]
proba["Oracle (vrai risque)"] = p_oracle

rng = np.random.default_rng(SEED)
idx_boot = [rng.integers(0, len(yt), len(yt)) for _ in range(B)]
resultats = {}
for nom, p in proba.items():
    point = mesures(yt, p)
    reps = pd.DataFrame([mesures(yt[i], p[i]) for i in idx_boot])
    resultats[nom] = {k: {"estimation": round(float(v), 4),
                          "ic95": [round(float(reps[k].quantile(0.025)), 4),
                                   round(float(reps[k].quantile(0.975)), 4)]}
                      for k, v in point.items()}
    if nom in auc_cv:
        resultats[nom]["auc_validation_croisee"] = auc_cv[nom]

def difference(a, b):
    obs = roc_auc_score(yt, proba[a]) - roc_auc_score(yt, proba[b])
    bt = [roc_auc_score(yt[i], proba[a][i]) - roc_auc_score(yt[i], proba[b][i]) for i in idx_boot]
    return {"difference_auc": round(float(obs), 4),
            "ic95": [round(float(np.quantile(bt, 0.025)), 4), round(float(np.quantile(bt, 0.975)), 4)]}

differences = {
    "M2 moins M1": difference("M2 Logistique avec splines", "M1 Logistique linéaire"),
    "M3 moins M1": difference("M3 Gradient boosting (réglé)", "M1 Logistique linéaire"),
    "Oracle moins M1": difference("Oracle (vrai risque)", "M1 Logistique linéaire"),
    "Oracle moins M2": difference("Oracle (vrai risque)", "M2 Logistique avec splines"),
}
# Part de la discrimination atteignable captée par le modèle retenu
auc_o = resultats["Oracle (vrai risque)"]["auc"]["estimation"]
auc_r = resultats[retenu]["auc"]["estimation"]
part = (auc_r - 0.5) / (auc_o - 0.5)

sortie = {"taille_echantillon": taille, "auc_validation_croisee": auc_cv,
          "regle_de_choix": "le plus simple, sauf gain d'AUC en validation croisée >= 0,01",
          "modele_retenu": retenu, "reglage_gradient_boosting": MODELES["M3 Gradient boosting (réglé)"].best_params_,
          "test": resultats, "differences_appariees": differences,
          "part_de_la_discrimination_atteignable": round(float(part), 3)}
json.dump(sortie, open("performances.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in sortie.items() if k != "test"}, ensure_ascii=False, indent=1))
for nom, r in resultats.items():
    print(nom, {k: v["estimation"] for k, v in r.items() if isinstance(v, dict)})

# ------------------------------------------------------------------ figures
coul = {"M1 Logistique linéaire": "#2b5d63", "M2 Logistique avec splines": "#3f9aa5",
        "M3 Gradient boosting (réglé)": "#c0583e", "Oracle (vrai risque)": "#888888"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for nom, p in proba.items():
    st = "--" if nom.startswith("Oracle") else "-"
    fpr, tpr, _ = roc_curve(yt, p)
    ax[0].plot(fpr, tpr, st, color=coul[nom], lw=2, label=f"{nom} ({resultats[nom]['auc']['estimation']:.3f})")
    o = np.argsort(p)
    ax[1].plot(p[o], lowess(yt, p, frac=2 / 3, it=0, return_sorted=False)[o], st, color=coul[nom], lw=2,
               label=f"{nom.split(' (')[0]} : pente {resultats[nom]['pente_calibration']['estimation']:.2f}")
ax[0].plot([0, 1], [0, 1], ":", color="grey")
ax[0].set(xlabel="1 - spécificité", ylabel="Sensibilité", title="Discrimination (jeu de test, AUC)")
ax[1].plot([0, 0.8], [0, 0.8], ":", color="grey")
ax[1].set(xlim=(0, 0.8), ylim=(0, 0.8), xlabel="Risque prédit", ylabel="Fréquence observée (lissage)",
          title="Calibration (jeu de test)")
seuils = np.linspace(0.05, 0.6, 56)
pt = yt.mean()
for nom, p in proba.items():
    nb = [(((p >= t) & (yt == 1)).mean() - ((p >= t) & (yt == 0)).mean() * t / (1 - t)) for t in seuils]
    ax[2].plot(seuils, nb, "--" if nom.startswith("Oracle") else "-", color=coul[nom], lw=2,
               label=nom.split(" (")[0])
ax[2].plot(seuils, [pt - (1 - pt) * t / (1 - t) for t in seuils], color="#c8964f", lw=1.2, label="Tous")
ax[2].axhline(0, color="grey", ls=":", label="Aucun")
ax[2].set(ylim=(-0.02, pt * 1.05), xlabel="Seuil de risque", ylabel="Bénéfice net",
          title="Courbe de décision (jeu de test)")
for a in ax:
    a.legend(frameon=False, fontsize=7.5); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("1 discrimination et calibration.png", dpi=160)

pi = permutation_importance(MODELES[retenu], X_test, y_test, scoring="roc_auc", n_repeats=30, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh(imp.index, imp.values, color="#3f7f86")
ax.set(xlabel="Perte d'AUC quand la variable est permutée", title=f"Importance des variables ({retenu})")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("2 importance des variables.png", dpi=160)
