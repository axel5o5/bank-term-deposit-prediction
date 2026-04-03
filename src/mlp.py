# Step 3: MLP
import time
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import average_precision_score

from src import plots, utils

SEED = 42

ARCHITECTURES = [(64,), (128, 64), (256, 128, 64)]
ACTIVATIONS    = ["relu", "tanh"]
LR_VALS        = [0.001, 0.01, 0.1]

_ARCH_MAP = {str(a): a for a in ARCHITECTURES}


def _fit(hidden_layer_sizes, activation, lr, X, y, max_iter=500):
    m = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        learning_rate_init=lr,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=SEED,
        verbose=False,
    )
    m.fit(X, y)
    return m


def _val_auc(m, X_val, y_val):
    return average_precision_score(y_val, m.predict_proba(X_val)[:, 1])


def _arch_sweep(X_tr, y_tr, X_val, y_val):
    results = {}
    for arch in ARCHITECTURES:
        m = _fit(arch, "relu", 0.001, X_tr, y_tr)
        auc = _val_auc(m, X_val, y_val)
        results[str(arch)] = {"model": m, "loss_curve": m.loss_curve_, "val_auc_pr": auc}
        print(f"  arch={str(arch):<20}  iters={m.n_iter_:<5}  val_auc_pr={auc:.4f}")
    return results


def _activation_sweep(X_tr, y_tr, X_val, y_val, best_arch):
    results = {}
    for act in ACTIVATIONS:
        m = _fit(best_arch, act, 0.001, X_tr, y_tr)
        auc = _val_auc(m, X_val, y_val)
        results[act] = {"model": m, "loss_curve": m.loss_curve_, "val_auc_pr": auc}
        print(f"  activation={act:<6}  iters={m.n_iter_:<5}  val_auc_pr={auc:.4f}")
    return results


def _lr_sweep(X_tr, y_tr, X_val, y_val, best_arch, best_act):
    results = {}
    for lr in LR_VALS:
        m = _fit(best_arch, best_act, lr, X_tr, y_tr)
        auc = _val_auc(m, X_val, y_val)
        results[lr] = {"model": m, "loss_curve": m.loss_curve_, "val_auc_pr": auc}
        print(f"  lr={lr:<6}  iters={m.n_iter_:<5}  val_auc_pr={auc:.4f}")
    return results


def run(splits):
    X_tr_sc, X_val_sc, X_te_sc = splits["X_tr_sc"], splits["X_val_sc"], splits["X_te_sc"]
    y_tr,    y_val,    y_te     = splits["y_tr"],    splits["y_val"],    splits["y_te"]

    # ── Architecture sweep ───────────────────────────────────────────────────
    print("=== MLP: Architecture Sweep (relu, lr=0.001) ===")
    arch_results = _arch_sweep(X_tr_sc, y_tr, X_val_sc, y_val)
    best_arch_str   = max(arch_results, key=lambda k: arch_results[k]["val_auc_pr"])
    best_arch_tuple = _ARCH_MAP[best_arch_str]
    print(f"  -> best arch: {best_arch_str}")

    fig = plots.plot_lr_comparison(
        list(arch_results.keys()),
        [arch_results[k]["val_auc_pr"] for k in arch_results],
        metric="AUC-PR",
        title="MLP: Architecture vs Val AUC-PR",
        xlabel="architecture",
    )
    plots.save(fig, "mlp_arch_comparison.png")
    plots.show(fig)

    # Loss curve for each arch
    for arch_str, r in arch_results.items():
        safe = arch_str.replace(" ", "").replace(",", "_").replace("(", "").replace(")", "")
        fig = plots.plot_loss_curves(r["loss_curve"], title=f"MLP Loss Curve (arch={arch_str})", xlabel="Epoch")
        plots.save(fig, f"mlp_loss_arch_{safe}.png")
        plots.show(fig)

    # ── Activation sweep ─────────────────────────────────────────────────────
    print(f"\n=== MLP: Activation Sweep (arch={best_arch_str}, lr=0.001) ===")
    act_results = _activation_sweep(X_tr_sc, y_tr, X_val_sc, y_val, best_arch_tuple)
    best_act = max(act_results, key=lambda k: act_results[k]["val_auc_pr"])
    print(f"  -> best activation: {best_act}")

    # ── Learning rate sweep ──────────────────────────────────────────────────
    print(f"\n=== MLP: Learning Rate Sweep (arch={best_arch_str}, act={best_act}) ===")
    lr_results = _lr_sweep(X_tr_sc, y_tr, X_val_sc, y_val, best_arch_tuple, best_act)
    best_lr = max(lr_results, key=lambda k: lr_results[k]["val_auc_pr"])
    print(f"  -> best lr: {best_lr}")

    fig = plots.plot_lr_comparison(
        LR_VALS,
        [lr_results[lr]["val_auc_pr"] for lr in LR_VALS],
        metric="AUC-PR",
        title="MLP: Learning Rate vs Val AUC-PR",
    )
    plots.save(fig, "mlp_lr_comparison.png")
    plots.show(fig)

    for lr, r in lr_results.items():
        fig = plots.plot_loss_curves(r["loss_curve"], title=f"MLP Loss Curve (lr={lr})", xlabel="Epoch")
        plots.save(fig, f"mlp_loss_lr{lr}.png")
        plots.show(fig)

    # ── RandomizedSearchCV for final model ──────────────────────────────────
    print("\n=== MLP: RandomizedSearchCV (n_iter=20, cv=3) ===")
    param_dist = {
        "hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128), (256, 128, 64)],
        "activation":         ["relu", "tanh"],
        "learning_rate_init": [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1],
        "alpha":              [1e-5, 1e-4, 1e-3, 1e-2],  # L2 regularisation
    }
    base = MLPClassifier(
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=SEED,
    )
    search = RandomizedSearchCV(
        base, param_dist,
        n_iter=20, cv=3,
        scoring="average_precision",
        random_state=SEED, n_jobs=-1, verbose=0,
    )
    search.fit(X_tr_sc, y_tr)
    print(f"  best CV AUC-PR : {search.best_score_:.4f}")
    print(f"  best params    : {search.best_params_}")

    # ── Final model (tuned params) ───────────────────────────────────────────
    best = search.best_params_
    print(f"\n=== MLP: Final Model ===")
    t0 = time.time()
    final_model = MLPClassifier(
        hidden_layer_sizes=best["hidden_layer_sizes"],
        activation=best["activation"],
        learning_rate_init=best["learning_rate_init"],
        alpha=best["alpha"],
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=SEED,
    )
    final_model.fit(X_tr_sc, y_tr)
    train_time = time.time() - t0

    y_pred = final_model.predict(X_te_sc)
    y_prob = final_model.predict_proba(X_te_sc)[:, 1]
    metrics = utils.eval_metrics(y_te, y_pred, y_prob)
    print(f"  train time: {train_time:.2f}s  iters: {final_model.n_iter_}")
    print("  Test metrics:", {k: f"{v:.4f}" for k, v in metrics.items()})

    fig = plots.plot_confusion(y_te, y_pred, title="MLP Confusion Matrix (Test)")
    plots.save(fig, "mlp_confusion.png")
    plots.show(fig)

    return {
        "model":        final_model,
        "metrics":      metrics,
        "train_time":   train_time,
        "arch_results": arch_results,
        "act_results":  act_results,
        "lr_results":   lr_results,
        "best_arch":    best_arch_str,
        "best_act":     best_act,
        "best_lr":      best_lr,
        "tuned_params": best,
        "y_prob_test":  y_prob,
        "y_pred_test":  y_pred,
    }
