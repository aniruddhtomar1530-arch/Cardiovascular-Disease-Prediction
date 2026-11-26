import argparse, json, os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, roc_auc_score, classification_report)
warnings.filterwarnings("ignore")
SEED = 42
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="cardio_train.csv"); ap.add_argument("--out", default=".")
a = ap.parse_args()
FIG = os.path.join(a.out, "figures"); os.makedirs(FIG, exist_ok=True)
sns.set_theme(style="whitegrid")

# ---------------- 1. LOAD & CLEAN ----------------
df = pd.read_csv(a.data, sep=";").drop(columns="id")
n0 = len(df)
df = df.drop_duplicates()
df["age"] = (df["age"] / 365.25).round(1)                       # days -> years
df = df[(df.ap_hi.between(70, 250)) & (df.ap_lo.between(40, 200)) & (df.ap_hi > df.ap_lo)]
df = df[df.height.between(130, 210) & df.weight.between(35, 180)]
print(f"Cleaning: {n0} -> {len(df)} rows ({n0-len(df)} removed)")

# ---------------- 2. FEATURE ENGINEERING / ENCODING ----------------
df["bmi"] = df.weight / (df.height / 100) ** 2
df["pulse_pressure"] = df.ap_hi - df.ap_lo
df["gender"] = (df.gender == 2).astype(int)                      # 1=male, 0=female
df = df[df.bmi.between(12, 60)]
# cholesterol & gluc are ordinal (1<2<3): kept ordinal, so no one-hot needed
X, y = df.drop(columns="cardio"), df["cardio"]
print("Final shape:", X.shape, "| class balance:", y.value_counts(normalize=True).round(3).to_dict())

# ---------------- 3. EDA ----------------
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
sns.countplot(x=y, ax=ax[0, 0]).set(title="Target distribution (0=No CVD, 1=CVD)")
for i, c in enumerate(["age", "bmi", "ap_hi"]):
    sns.kdeplot(data=df, x=c, hue="cardio", fill=True, common_norm=False, ax=ax[0, 1 + i if i < 2 else 2]) if i < 2 else None
sns.kdeplot(data=df, x="ap_hi", hue="cardio", fill=True, common_norm=False, ax=ax[1, 0]).set(title="Systolic BP by class")
sns.barplot(data=df, x="cholesterol", y="cardio", ax=ax[1, 1]).set(title="CVD rate by cholesterol level")
sns.barplot(data=df, x="gluc", y="cardio", ax=ax[1, 2]).set(title="CVD rate by glucose level")
ax[0, 1].set_title("Age by class"); ax[0, 2].set_title("BMI by class")
plt.tight_layout(); plt.savefig(f"{FIG}/01_eda.png", dpi=130); plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix"); plt.tight_layout(); plt.savefig(f"{FIG}/02_correlation.png", dpi=130); plt.close()

# ---------------- 4. SPLIT ----------------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)

# ---------------- 5. MODELS + TUNING ----------------
# Scaling is inside the pipeline -> no data leakage in CV.
specs = {
 "Decision Tree": (Pipeline([("clf", DecisionTreeClassifier(random_state=SEED))]),
    {"clf_max_depth": [4, 6, 8, 10], "clfmin_samples_leaf": [20, 50, 100], "clf_criterion": ["gini", "entropy"]}),
 "Naive Bayes": (Pipeline([("sc", StandardScaler()), ("clf", GaussianNB())]),
    {"clf__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]}),
 "KNN": (Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_jobs=-1))]),
    {"clf_n_neighbors": [15, 31, 51], "clf_weights": ["uniform"]}),
 "ANN (MLP)": (Pipeline([("sc", StandardScaler()), ("clf", MLPClassifier(max_iter=300, early_stopping=True,
                                                         n_iter_no_change=10, random_state=SEED))]),
    {"clf_hidden_layer_sizes": [(32,), (64, 32)], "clfalpha": [1e-4, 1e-2], "clf_learning_rate_init": [1e-3]}),
}
best, rows, cms, rocs, cvrows = {}, [], {}, {}, []
for name, (pipe, grid) in specs.items():
    sub = Xtr.sample(12000, random_state=SEED)   # tune on subsample for speed, refit on full train
    gs = GridSearchCV(pipe, grid, cv=3, scoring="f1", n_jobs=-1, refit=False).fit(sub, ytr.loc[sub.index])
    m = pipe.set_params(**gs.best_params_).fit(Xtr, ytr); best[name] = m
    print(f"{name}: best params {gs.best_params_}")
    cv = cross_validate(m, Xtr, ytr, cv=skf, n_jobs=-1,
                        scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    cvrows.append({"Model": name, **{k: f"{cv['test_'+k].mean():.4f} ± {cv['test_'+k].std():.4f}"
                                      for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]}})
    p = m.predict(Xte); pr = m.predict_proba(Xte)[:, 1]
    rows.append({"Model": name, "Accuracy": accuracy_score(yte, p), "Precision": precision_score(yte, p),
                 "Recall": recall_score(yte, p), "F1-Score": f1_score(yte, p),
                 "ROC-AUC": roc_auc_score(yte, pr), "Best params": str(gs.best_params_)})
    cms[name] = confusion_matrix(yte, p); rocs[name] = roc_curve(yte, pr)
    print(classification_report(yte, p, target_names=["No CVD", "CVD"], digits=4))

res = pd.DataFrame(rows).set_index("Model"); cvdf = pd.DataFrame(cvrows).set_index("Model")
res.round(4).to_csv(os.path.join(a.out, "results_test.csv")); cvdf.to_csv(os.path.join(a.out, "results_cv.csv"))
print("\nTEST RESULTS\n", res.drop(columns="Best params").round(4)); print("\n5-FOLD CV\n", cvdf)

# ---------------- 6. PLOTS ----------------
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for k, (n, cm) in zip(ax, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=k,
                xticklabels=["No CVD", "CVD"], yticklabels=["No CVD", "CVD"])
    k.set(title=n, xlabel="Predicted", ylabel="Actual")
plt.tight_layout(); plt.savefig(f"{FIG}/03_confusion_matrices.png", dpi=130); plt.close()

plt.figure(figsize=(7, 6))
for n, (f, t, _) in rocs.items(): plt.plot(f, t, label=f"{n} (AUC={res.loc[n,'ROC-AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC curves"); plt.legend()
plt.tight_layout(); plt.savefig(f"{FIG}/04_roc.png", dpi=130); plt.close()

res[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].plot.bar(figsize=(10, 5), rot=0, ylim=(0.5, 0.85))
plt.title("Model comparison (hold-out test set)"); plt.legend(loc="lower right", ncol=5)
plt.tight_layout(); plt.savefig(f"{FIG}/05_model_comparison.png", dpi=130); plt.close()

# ---------------- 7. FEATURE IMPORTANCE ----------------
dt = best["Decision Tree"].named_steps["clf"]
imp_dt = pd.Series(dt.feature_importances_, X.columns).sort_values()
imp = {"Decision Tree (Gini)": imp_dt}
for n in ["Naive Bayes", "KNN", "ANN (MLP)"]:
    s = X.sample(2000, random_state=SEED); ys = y.loc[s.index]
    pi = permutation_importance(best[n], s, ys, n_repeats=3, scoring="f1", random_state=SEED, n_jobs=-1)
    imp[n + " (permutation)"] = pd.Series(pi.importances_mean, X.columns)
fig, ax = plt.subplots(1, 4, figsize=(20, 5))
for k, (n, s) in zip(ax, imp.items()):
    s.sort_values().plot.barh(ax=k, color="teal"); k.set_title(n)
plt.tight_layout(); plt.savefig(f"{FIG}/06_feature_importance.png", dpi=130); plt.close()
pd.DataFrame(imp).round(4).to_csv(os.path.join(a.out, "feature_importance.csv"))

plt.figure(figsize=(22, 9)); plot_tree(DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=SEED).fit(Xtr, ytr),
    feature_names=X.columns, class_names=["No CVD", "CVD"], filled=True, fontsize=8)
plt.title("Decision tree (depth 3, for interpretability)"); plt.savefig(f"{FIG}/07_tree.png", dpi=110, bbox_inches="tight"); plt.close()

# ---------------- 8. SAVE BEST MODEL + DEMO ----------------
import joblib
champ = res["F1-Score"].idxmax(); joblib.dump({"model": best[champ], "features": list(X.columns)},
                                              os.path.join(a.out, "best_model.joblib"))
print("\nBest model by F1:", champ)
demo = pd.DataFrame([{"age": 58, "gender": 1, "height": 172, "weight": 92, "ap_hi": 150, "ap_lo": 95, "cholesterol": 3,
                      "gluc": 2, "smoke": 1, "alco": 0, "active": 0, "bmi": 92/1.72**2, "pulse_pressure": 55}])[X.columns]
print("Demo patient risk probability:", round(float(best[champ].predict_proba(demo)[0, 1]), 3))
json.dump({"best": champ, "n_rows": len(df)}, open(os.path.join(a.out, "summary.json"), "w"))
