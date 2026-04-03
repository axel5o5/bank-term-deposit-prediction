# Step 2: GBDT (XGBoost)
import time
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import average_precision_score
from scipy.stats import randint, uniform

from src import plots, utils

SEED = 42
LR_VALS = [0.01, 0.1, 0.3]


def _pos_weight(y):
    counts = np.bincount(y)
    return counts[0] / counts[1]


def _lr_sweep(X_tr, y_tr, X_val, y_val, pos_weight):
    results = {}
    for lr in LR_VALS:
        m = XGBClassifier(
            n_estimators=1000,
            learning_rate=lr,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            early_stopping_rounds=50,
            random_state=SEED,
        )
        m.fit(
            X_tr, y_tr,
            eval_set=[(X_tr, y_tr), (X_val, y_val)],
            verbose=False,
        )
        evals = m.evals_result()
        y_prob = m.predict_proba(X_val)[:, 1]
        results[lr] = {
            "model": m,
            "train_loss": evals["validation_0"]["logloss"],
            "val_loss":   evals["validation_1"]["logloss"],
            "best_iter":  m.best_iteration,
            "val_auc_pr": average_precision_score(y_val, y_prob),
        }
        print(f"  lr={lr:<5}  best_iter={m.best_iteration:<5}  val_auc_pr={results[lr]['val_auc_pr']:.4f}")
    return results


def _tune(X_tr, y_tr, X_val, y_val, pos_weight, best_lr):
    # RandomizedSearchCV on depth/subsample/reg -- no early stopping during CV
    # (eval_set not available inside CV folds); refit best params with early stopping after.
    param_dist = {
        "max_depth":        randint(3, 10),
        "subsample":        uniform(0.5, 0.5),
        "colsample_bytree": uniform(0.5, 0.5),
        "reg_alpha":        uniform(0.0, 1.0),
        "reg_lambda":       uniform(0.5, 2.0),
        "min_child_weight": randint(1, 10),
    }
    base = XGBClassifier(
        n_estimators=300,
        learning_rate=best_lr,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=SEED,
    )
    search = RandomizedSearchCV(
        base, param_dist,
        n_iter=30, cv=3,
        scoring="average_precision",
        random_state=SEED, n_jobs=-1, verbose=0,
    )
    search.fit(X_tr, y_tr)
    print(f"  best CV AUC-PR : {search.best_score_:.4f}")
    print(f"  best params    : {search.best_params_}")

    # Refit with early stopping using the held-out val set
    final = XGBClassifier(
        n_estimators=1000,
        learning_rate=best_lr,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        early_stopping_rounds=50,
        random_state=SEED,
        **search.best_params_,
    )
    final.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return final, search.best_params_


def run(splits):
    X_tr,    X_val,    X_te  = splits["X_tr"],    splits["X_val"],    splits["X_te"]
    y_tr,    y_val,    y_te  = splits["y_tr"],    splits["y_val"],    splits["y_te"]

    pos_weight = _pos_weight(y_tr.values)
    print(f"class imbalance -> scale_pos_weight={pos_weight:.2f}")

    # ── Learning rate sweep ──────────────────────────────────────────────────
    print("\n=== GBDT: Learning Rate Sweep ===")
    lr_results = _lr_sweep(X_tr, y_tr, X_val, y_val, pos_weight)

    for lr in LR_VALS:
        r = lr_results[lr]
        fig = plots.plot_loss_curves(
            r["train_loss"], r["val_loss"],
            title=f"GBDT Loss (lr={lr}, stopped at iter {r['best_iter']})",
        )
        plots.save(fig, f"gbdt_loss_lr{lr}.png")
        plots.show(fig)

    fig = plots.plot_lr_comparison(
        LR_VALS,
        [lr_results[lr]["val_auc_pr"] for lr in LR_VALS],
        metric="AUC-PR",
        title="GBDT: Learning Rate vs Val AUC-PR",
    )
    plots.save(fig, "gbdt_lr_comparison.png")
    plots.show(fig)

    # ── Hyperparameter tuning ────────────────────────────────────────────────
    best_lr = max(LR_VALS, key=lambda lr: lr_results[lr]["val_auc_pr"])
    print(f"\n=== GBDT: RandomizedSearchCV (n_iter=30, cv=3, lr={best_lr}) ===")
    final_model, best_params = _tune(X_tr, y_tr, X_val, y_val, pos_weight, best_lr)

    # ── Test eval + timing ───────────────────────────────────────────────────
    t0 = time.time()
    final_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    train_time = time.time() - t0

    # ── Feature importance (from timed fit) ──────────────────────────────────
    fig = plots.plot_feature_importance(
        final_model.feature_importances_,
        X_tr.columns.tolist(),
        title="GBDT Feature Importance (tuned model)",
    )
    plots.save(fig, "gbdt_feature_importance.png")
    plots.show(fig)

    y_pred = final_model.predict(X_te)
    y_prob = final_model.predict_proba(X_te)[:, 1]
    metrics = utils.eval_metrics(y_te, y_pred, y_prob)
    print(f"\nTrain time (final fit): {train_time:.2f}s")
    print("Test metrics:", {k: f"{v:.4f}" for k, v in metrics.items()})

    fig = plots.plot_confusion(y_te, y_pred, title="GBDT Confusion Matrix (Test)")
    plots.save(fig, "gbdt_confusion.png")
    plots.show(fig)

    return {
        "model":       final_model,
        "metrics":     metrics,
        "train_time":  train_time,
        "lr_results":  lr_results,
        "best_params": best_params,
        "y_prob_test": y_prob,
        "y_pred_test": y_pred,
    }
