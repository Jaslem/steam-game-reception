"""
Predicting Player Reception of Steam Games from Store-Page Information
======================================================================

Full pipeline: data loading -> exploratory analysis -> preprocessing ->
model training (Logistic Regression, Random Forest, Histogram Gradient
Boosting) with cross-validated hyperparameter search -> evaluation on a
held-out test set -> additional analysis (temporal split, learning curves,
feature importance).

Run:  python steam_reception.py
Outputs go to ./figures and ./results.
"""

import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     learning_curve, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "steam.csv"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

MIN_RATINGS = 20        # games need enough reviews for a reliable label
POSITIVE_CUTOFF = 0.80  # Steam's "Very Positive" threshold
TOP_TAGS = 40           # number of SteamSpy tags kept as binary features

# ---------------------------------------------------------------- plot style
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
MODEL_COLORS = {"Logistic Regression": BLUE, "Random Forest": ORANGE,
                "Gradient Boosting": AQUA}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def split_multi(series):
    return series.fillna("").apply(lambda s: [t for t in s.split(";") if t])


# ============================================================ 1. load + label
def load_data():
    df = pd.read_csv(DATA)
    df["total_ratings"] = df["positive_ratings"] + df["negative_ratings"]
    df["positive_ratio"] = df["positive_ratings"] / df["total_ratings"].replace(0, np.nan)
    df["release_date"] = pd.to_datetime(df["release_date"])
    return df


# ======================================================= 2. exploratory plots
def eda(raw, df):
    stats = {
        "raw_games": int(len(raw)),
        "games_after_filter": int(len(df)),
        "raw_columns": int(raw.shape[1] - 2),
        "missing_values_raw": int(raw.drop(columns=["positive_ratio"]).isna().sum().sum()),
        "positive_class_share": float(df["well_received"].mean()),
        "median_positive_ratio": float(df["positive_ratio"].median()),
        "median_price": float(df["price"].median()),
        "share_free": float((df["price"] == 0).mean()),
        "release_year_min": int(df["release_date"].dt.year.min()),
        "release_year_max": int(df["release_date"].dt.year.max()),
    }

    # (a) distribution of positive-review ratio with the label cutoff
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(df["positive_ratio"], bins=50, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.axvline(POSITIVE_CUTOFF, color=TEXT, linestyle="--", linewidth=1.2)
    ax.text(POSITIVE_CUTOFF + 0.01, ax.get_ylim()[1] * 0.9,
            "cutoff = 0.80\n(Very Positive)", color=TEXT, fontsize=9, va="top")
    ax.set_xlabel("Share of positive reviews")
    ax.set_ylabel("Number of games")
    ax.set_title(f"Distribution of review positivity (n = {len(df):,})", loc="left")
    save(fig, "eda_ratio_hist")

    # (b) label balance
    counts = df["well_received"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    bars = ax.bar(["Not well-received\n(< 80%)", "Well-received\n(>= 80%)"],
                  counts.values, color=[ORANGE, BLUE], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 150,
                f"{v:,}\n({v / counts.sum():.1%})", ha="center", fontsize=9, color=TEXT)
    ax.set_ylim(0, counts.max() * 1.22)
    ax.set_ylabel("Number of games")
    ax.set_title("Class balance of the target", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, "eda_class_balance")

    # (c) well-received rate by genre
    g = df[["well_received"]].join(split_multi(df["genres"]).rename("g")).explode("g")
    rate = g.groupby("g")["well_received"].agg(["mean", "size"])
    rate = rate[rate["size"] >= 300].sort_values("mean")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(rate.index, rate["mean"], color=BLUE, height=0.6)
    ax.axvline(df["well_received"].mean(), color=TEXT, linestyle="--", linewidth=1)
    ax.text(df["well_received"].mean() + 0.005, len(rate) - 0.4, "overall rate", fontsize=8.5, color=TEXT2)
    for i, (m, n) in enumerate(zip(rate["mean"], rate["size"])):
        ax.text(m + 0.005, i, f"{m:.0%}  (n={n:,})", va="center", fontsize=8, color=TEXT2)
    ax.set_xlim(0, rate["mean"].max() + 0.17)
    ax.set_xlabel("Share of games that are well-received")
    ax.set_title("Well-received rate by Steam genre (genres with >= 300 games)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "eda_genre_rate")

    # (d) price bucket and release year
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    bins = [-0.01, 0, 2, 5, 10, 20, 1000]
    labels = ["Free", "<$2", "$2-5", "$5-10", "$10-20", ">$20"]
    pb = pd.cut(df["price"], bins=bins, labels=labels)
    pr = df.groupby(pb, observed=False)["well_received"].mean()
    axes[0].bar(pr.index.astype(str), pr.values, color=BLUE, width=0.6)
    axes[0].set_ylabel("Share well-received")
    axes[0].set_xlabel("Price (USD)")
    axes[0].set_title("By price", loc="left")
    axes[0].grid(axis="x", visible=False)
    yr = df.groupby(df["release_date"].dt.year)["well_received"].agg(["mean", "size"])
    yr = yr[yr["size"] >= 50]
    axes[1].plot(yr.index, yr["mean"], color=BLUE, marker="o", markersize=5)
    axes[1].set_xlabel("Release year")
    axes[1].set_title("By release year (years with >= 50 games)", loc="left")
    for ax in axes:
        ax.set_ylim(0, 0.75)
    save(fig, "eda_price_year")

    # (e) games released per year (volume)
    vol = df["release_date"].dt.year.value_counts().sort_index()
    vol = vol[vol.index >= 2006]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(vol.index, vol.values, color=BLUE, width=0.7)
    ax.set_title("Games released per year in the filtered dataset", loc="left")
    ax.set_ylabel("Games")
    ax.grid(axis="x", visible=False)
    save(fig, "eda_volume_year")

    return stats


# ========================================================= 3. preprocessing
def build_features(df):
    """Only information visible on the store page at launch is used.
    Review counts, owners and playtime are excluded to avoid target leakage."""
    X = pd.DataFrame(index=df.index)
    X["price"] = df["price"]
    X["log_price"] = np.log1p(df["price"])
    X["is_free"] = (df["price"] == 0).astype(int)
    X["release_year"] = df["release_date"].dt.year
    X["release_month"] = df["release_date"].dt.month
    X["english"] = df["english"]
    X["required_age"] = df["required_age"]
    X["log_achievements"] = np.log1p(df["achievements"])
    X["has_achievements"] = (df["achievements"] > 0).astype(int)
    plats = split_multi(df["platforms"])
    X["mac"] = plats.apply(lambda p: int("mac" in p))
    X["linux"] = plats.apply(lambda p: int("linux" in p))
    X["name_length"] = df["name"].astype(str).str.len()

    dev = df["developer"].fillna("unknown")
    pub = df["publisher"].fillna("unknown")
    X["self_published"] = (dev == pub).astype(int)
    # number of earlier games by the same developer/publisher (uses only past info)
    order = df.sort_values("release_date").index
    X.loc[order, "dev_prior_games"] = dev.loc[order].groupby(dev.loc[order]).cumcount().values
    X.loc[order, "pub_prior_games"] = pub.loc[order].groupby(pub.loc[order]).cumcount().values
    X["log_dev_prior"] = np.log1p(X["dev_prior_games"])
    X["log_pub_prior"] = np.log1p(X["pub_prior_games"])
    X = X.drop(columns=["dev_prior_games", "pub_prior_games"])

    for col, prefix, keep in [("genres", "genre", None),
                              ("categories", "cat", None),
                              ("steamspy_tags", "tag", TOP_TAGS)]:
        lists = split_multi(df[col])
        X[f"n_{prefix}s"] = lists.apply(len)
        cnt = Counter(t for lst in lists for t in lst)
        vocab = [t for t, c in cnt.most_common(keep) if c >= 100]
        for t in vocab:
            name = f"{prefix}_" + t.lower().replace(" ", "_").replace("-", "_")
            X[name] = lists.apply(lambda l, t=t: int(t in l))
    return X.astype(float)


# ============================================================ 4. modelling
def make_models():
    return {
        "Logistic Regression": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=3000, random_state=SEED))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [300], "max_depth": [10, 20, None],
             "min_samples_leaf": [1, 5, 10], "max_features": ["sqrt", 0.3]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=SEED),
            {"learning_rate": [0.03, 0.1], "max_iter": [300, 600],
             "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]},
        ),
    }


def scores(y, pred, proba):
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba)}


def main():
    t0 = time.time()
    raw = load_data()
    df = raw[raw["total_ratings"] >= MIN_RATINGS].copy().reset_index(drop=True)
    df["well_received"] = (df["positive_ratio"] >= POSITIVE_CUTOFF).astype(int)
    stats = eda(raw, df)

    X = build_features(df)
    y = df["well_received"].values
    stats["n_features"] = int(X.shape[1])
    stats["feature_names"] = list(X.columns)
    print(f"Samples: {len(X):,}  Features: {X.shape[1]}  Positive share: {y.mean():.3f}")

    # correlation of numeric features with target
    num_cols = ["log_price", "release_year", "log_achievements", "n_genres",
                "n_cats", "n_tags", "log_dev_prior", "log_pub_prior",
                "name_length", "mac", "linux", "self_published"]
    corr = X[num_cols].assign(well_received=y).corr()
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.55 else TEXT)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Pearson correlation")
    ax.set_title("Correlation among engineered numeric features and the target", loc="left")
    save(fig, "eda_correlation")

    # --- stratified 80/20 split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              stratify=y, random_state=SEED)
    stats["n_train"], stats["n_test"] = int(len(X_tr)), int(len(X_te))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results, best_models, cv_info = {}, {}, {}
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    results["Majority Baseline"] = scores(y_te, dummy.predict(X_te),
                                          np.full(len(y_te), y_tr.mean()))

    for name, (est, grid) in make_models().items():
        s = time.time()
        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        best_models[name] = best
        proba = best.predict_proba(X_te)[:, 1]
        results[name] = scores(y_te, (proba >= 0.5).astype(int), proba)
        i = gs.best_index_
        cv_info[name] = {"best_params": gs.best_params_,
                         "cv_auc_mean": float(gs.cv_results_["mean_test_score"][i]),
                         "cv_auc_std": float(gs.cv_results_["std_test_score"][i]),
                         "configs_tried": int(len(gs.cv_results_["params"])),
                         "search_seconds": round(time.time() - s, 1)}
        print(f"{name}: {cv_info[name]}  test={results[name]}")

    res_df = pd.DataFrame(results).T
    res_df.to_csv(RES / "test_metrics.csv", float_format="%.4f")

    # --- figure: metric comparison
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    names = list(MODEL_COLORS)
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    w = 0.26
    xs = np.arange(len(metrics))
    for k, n in enumerate(names):
        vals = res_df.loc[n, metrics].values
        ax.bar(xs + (k - 1) * w, vals, width=w - 0.02, color=MODEL_COLORS[n], label=n)
    for j, m in enumerate(metrics):
        top = res_df.loc[names, m].max()
        ax.text(xs[j] + 0.26, top + 0.015, f"{top:.3f}", ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(xs, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score on test set")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13))
    ax.grid(axis="x", visible=False)
    save(fig, "results_metric_comparison")

    # --- figure: ROC curves
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for n in names:
        p = best_models[n].predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, color=MODEL_COLORS[n], label=f"{n} (AUC {results[n]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=TEXT2, linestyle=":", linewidth=1.2, label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the held-out test set", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "results_roc")

    # --- figure: confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), gridspec_kw={"wspace": 0.45})
    for ax, n in zip(axes, names):
        cm = confusion_matrix(y_te, best_models[n].predict(X_te))
        ax.imshow(cm, cmap=matplotlib.colors.ListedColormap(SEQ[:5]), vmin=0, vmax=cm.max() * 1.25)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm.sum():.1%})",
                        ha="center", va="center", fontsize=9, color=TEXT)
        ax.set_xticks([0, 1], ["Pred: not", "Pred: well"])
        ax.set_yticks([0, 1], ["True: not", "True: well"])
        ax.set_title(n, loc="left")
        ax.grid(False)
        results[n]["confusion_matrix"] = cm.tolist()
    save(fig, "results_confusion")

    # --- feature importance: permutation importance (best tree model) + LR coefficients
    best_tree = max(["Random Forest", "Gradient Boosting"], key=lambda n: results[n]["roc_auc"])
    stats["best_tree_model"] = best_tree
    pi = permutation_importance(best_models[best_tree], X_te, y_te, scoring="roc_auc",
                                n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
    imp.to_csv(RES / "permutation_importance.csv", float_format="%.5f")
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh(top.index, top.values, color=AQUA if best_tree == "Gradient Boosting" else ORANGE, height=0.6)
    ax.set_xlabel("Drop in test ROC-AUC when feature is shuffled")
    ax.set_title(f"Top 15 features: permutation importance ({best_tree})", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "results_permutation_importance")

    lr = best_models["Logistic Regression"].named_steps["clf"]
    coef = pd.Series(lr.coef_[0], index=X.columns).sort_values()
    coef.to_csv(RES / "logreg_coefficients.csv", float_format="%.4f")
    sel = pd.concat([coef.head(8), coef.tail(8)])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh(sel.index, sel.values, color=[ORANGE if v < 0 else BLUE for v in sel.values], height=0.6)
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_xlabel("Standardized coefficient (log-odds per 1 SD)")
    ax.set_title("Logistic Regression: strongest negative and positive features", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "results_logreg_coefficients")

    # --- learning curves (5-fold, training subsets)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    lc = {}
    for n in names:
        sizes, tr_s, va_s = learning_curve(best_models[n], X_tr, y_tr, cv=cv, scoring="roc_auc",
                                           train_sizes=np.linspace(0.1, 1.0, 6), n_jobs=-1)
        ax.plot(sizes, va_s.mean(1), color=MODEL_COLORS[n], marker="o", markersize=5, label=f"{n} (validation)")
        ax.plot(sizes, tr_s.mean(1), color=MODEL_COLORS[n], linestyle="--", linewidth=1.3, label=f"{n} (training)")
        lc[n] = {"sizes": sizes.tolist(), "train": tr_s.mean(1).tolist(), "val": va_s.mean(1).tolist()}
    ax.set_xlabel("Number of training games")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Learning curves (solid = validation, dashed = training)", loc="left")
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, "results_learning_curves")

    # --- temporal generalisation: train on games released before 2018, test on 2018-2019
    mask_old = (df["release_date"].dt.year < 2018).values
    temporal = {"n_train": int(mask_old.sum()), "n_test": int((~mask_old).sum()),
                "test_positive_share": float(y[~mask_old].mean())}
    for n in names:
        m = best_models[n].__class__(**best_models[n].get_params()) if n != "Logistic Regression" \
            else Pipeline([("scale", StandardScaler()),
                           ("clf", LogisticRegression(max_iter=3000, random_state=SEED,
                                                      C=cv_info[n]["best_params"]["clf__C"]))])
        m.fit(X[mask_old], y[mask_old])
        p = m.predict_proba(X[~mask_old])[:, 1]
        temporal[n] = scores(y[~mask_old], (p >= 0.5).astype(int), p)
    print("Temporal:", temporal)

    out = {"dataset": stats, "cv": cv_info,
           "test": {k: {m: (float(v) if not isinstance(v, list) else v) for m, v in d.items()}
                    for k, d in results.items()},
           "temporal": temporal, "learning_curves": lc,
           "top_permutation_importance": imp.head(15).round(5).to_dict(),
           "logreg_top_positive": coef.tail(8).round(4).to_dict(),
           "logreg_top_negative": coef.head(8).round(4).to_dict(),
           "runtime_seconds": round(time.time() - t0, 1)}
    with open(RES / "results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Done in {out['runtime_seconds']} s")


if __name__ == "__main__":
    main()
