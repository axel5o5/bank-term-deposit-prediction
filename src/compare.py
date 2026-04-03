# Step 4: GBDT vs MLP comparison
import pandas as pd

from src import plots, utils


def run(splits, gbdt_results, mlp_results):
    y_te = splits["y_te"]

    # ── Metrics table ────────────────────────────────────────────────────────
    print("=== GBDT vs MLP: Test Set Metrics ===")
    df = pd.DataFrame(
        {"GBDT": gbdt_results["metrics"], "MLP": mlp_results["metrics"]}
    ).round(4)
    print(df.to_string())

    # ── Training time ────────────────────────────────────────────────────────
    print(f"\nGBDT train time : {gbdt_results['train_time']:.2f}s")
    print(f"MLP  train time : {mlp_results['train_time']:.2f}s")

    # ── PR curves (both models on same axes) ─────────────────────────────────
    fig = plots.plot_pr_curves(
        y_te,
        {"GBDT": gbdt_results["y_prob_test"], "MLP": mlp_results["y_prob_test"]},
        title="Precision-Recall Curves (Test Set)",
    )
    plots.save(fig, "compare_pr_curves.png")
    plots.show(fig)

    # ── Metrics bar chart ────────────────────────────────────────────────────
    fig = plots.plot_metrics_comparison(
        gbdt_results["metrics"],
        mlp_results["metrics"],
        labels=("GBDT", "MLP"),
        title="GBDT vs MLP: Test Metrics",
    )
    plots.save(fig, "compare_metrics.png")
    plots.show(fig)

    return df
