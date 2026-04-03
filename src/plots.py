"""
All plotting lives here. Plotly is preferred; falls back to matplotlib if not installed.
Call show(fig) to display and save(fig, fname) to write to report/figures/.
"""

import os
import numpy as np
from sklearn.metrics import confusion_matrix

FIG_DIR = "report/figures"

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    _PLOTLY = True
except ImportError:
    import matplotlib.pyplot as plt
    _PLOTLY = False


# ── display / save ───────────────────────────

def show(fig):
    if _PLOTLY:
        fig.show()
    else:
        plt.show()
        plt.close()


def save(fig, fname):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = f"{FIG_DIR}/{fname}"
    if _PLOTLY:
        if fname.endswith(".html"):
            fig.write_html(path)
        else:
            fig.write_image(path)  # requires kaleido
    else:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# ── eda ──────────────────────────────────────

def plot_eda(X_tr, y_tr):
    if _PLOTLY:
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=("Class Distribution", "Age", "Campaign Contacts (clipped)")
        )
        counts = y_tr.value_counts().sort_index()
        fig.add_trace(go.Bar(
            x=["No", "Yes"], y=counts.values,
            marker_color=["#4C72B0", "#DD8452"], showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Histogram(
            x=X_tr["age"], nbinsx=30, marker_color="#4C72B0", showlegend=False,
        ), row=1, col=2)
        fig.add_trace(go.Histogram(
            x=X_tr["campaign"], nbinsx=10, marker_color="#4C72B0", showlegend=False,
        ), row=1, col=3)
        fig.update_layout(height=400, template="plotly_white", bargap=0.05)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        counts = y_tr.value_counts().sort_index()
        axes[0].bar(["No", "Yes"], counts.values, color=["#4C72B0", "#DD8452"])
        axes[0].set_title("Class Distribution")
        axes[1].hist(X_tr["age"], bins=30, color="#4C72B0", edgecolor="white")
        axes[1].set_title("Age")
        axes[2].hist(X_tr["campaign"], bins=10, color="#4C72B0", edgecolor="white")
        axes[2].set_title("Campaign Contacts (clipped)")
        fig.tight_layout()
    return fig


# ── loss curves ──────────────────────────────

def plot_loss_curves(train_losses, val_losses=None, title="Loss Curves", xlabel="Round"):
    epochs = list(range(1, len(train_losses) + 1))
    if _PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=train_losses, name="Train", line=dict(color="#4C72B0")))
        if val_losses is not None:
            fig.add_trace(go.Scatter(x=epochs, y=val_losses, name="Val", line=dict(color="#DD8452", dash="dash")))
        fig.update_layout(
            title=title, xaxis_title=xlabel, yaxis_title="Loss",
            template="plotly_white", height=400,
        )
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(epochs, train_losses, label="Train", color="#4C72B0")
        if val_losses is not None:
            ax.plot(epochs, val_losses, label="Val", color="#DD8452", linestyle="--")
        ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Loss")
        ax.legend(); fig.tight_layout()
    return fig


# ── confusion matrix ─────────────────────────

def plot_confusion(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    # Normalize per row (true class) for color; keep raw counts as labels
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    labels = [[f"{cm[i,j]}<br>({cm_norm[i,j]:.1%})" for j in range(2)] for i in range(2)]
    if _PLOTLY:
        fig = go.Figure(go.Heatmap(
            z=cm_norm, x=["Pred No", "Pred Yes"], y=["Act No", "Act Yes"],
            colorscale="Blues", zmin=0, zmax=1,
            text=labels, texttemplate="%{text}", showscale=False,
        ))
        fig.update_layout(title=title, template="plotly_white", height=350)
    else:
        flat_labels = [[f"{cm[i,j]}\n({cm_norm[i,j]:.1%})" for j in range(2)] for i in range(2)]
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(["Pred No", "Pred Yes"])
        ax.set_yticklabels(["Act No", "Act Yes"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, flat_labels[i][j], ha="center", va="center", fontsize=9)
        ax.set_title(title); fig.tight_layout()
    return fig


# ── feature importance ───────────────────────

def plot_feature_importance(importances, feature_names, title="Feature Importance", top_n=20):
    idx = np.argsort(importances)[-top_n:]
    names = [feature_names[i] for i in idx]
    vals  = importances[idx]
    if _PLOTLY:
        fig = go.Figure(go.Bar(
            x=vals, y=names, orientation="h", marker_color="#4C72B0",
        ))
        fig.update_layout(title=title, template="plotly_white", height=max(400, top_n * 22))
    else:
        fig, ax = plt.subplots(figsize=(8, max(5, top_n * 0.4)))
        ax.barh(names, vals, color="#4C72B0")
        ax.set_title(title); fig.tight_layout()
    return fig


# ── precision-recall curves ──────────────────

def plot_pr_curves(y_true, prob_dict, title="Precision-Recall Curves"):
    """prob_dict: {label: y_prob_array}"""
    from sklearn.metrics import precision_recall_curve, average_precision_score
    COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    if _PLOTLY:
        fig = go.Figure()
        for i, (label, y_prob) in enumerate(prob_dict.items()):
            prec, rec, _ = precision_recall_curve(y_true, y_prob)
            ap = average_precision_score(y_true, y_prob)
            fig.add_trace(go.Scatter(
                x=rec, y=prec,
                name=f"{label} (AP={ap:.3f})",
                line=dict(color=COLORS[i % len(COLORS)]),
            ))
        baseline = y_true.mean()
        fig.add_hline(y=baseline, line_dash="dash", line_color="grey",
                      annotation_text=f"baseline ({baseline:.3f})")
        fig.update_layout(
            title=title, xaxis_title="Recall", yaxis_title="Precision",
            xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
            template="plotly_white", height=420,
        )
    else:
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, (label, y_prob) in enumerate(prob_dict.items()):
            prec, rec, _ = precision_recall_curve(y_true, y_prob)
            ap = average_precision_score(y_true, y_prob)
            ax.plot(rec, prec, label=f"{label} (AP={ap:.3f})", color=COLORS[i % len(COLORS)])
        ax.axhline(y_true.mean(), linestyle="--", color="grey", label="baseline")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(title); ax.legend(); fig.tight_layout()
    return fig


# ── grouped metrics bar chart ─────────────────

def plot_metrics_comparison(metrics_a, metrics_b, labels=("A", "B"), title="Metrics Comparison"):
    keys   = list(metrics_a.keys())
    vals_a = [metrics_a[k] for k in keys]
    vals_b = [metrics_b[k] for k in keys]
    if _PLOTLY:
        fig = go.Figure([
            go.Bar(name=labels[0], x=keys, y=vals_a, marker_color="#4C72B0"),
            go.Bar(name=labels[1], x=keys, y=vals_b, marker_color="#DD8452"),
        ])
        fig.update_layout(
            barmode="group", title=title,
            yaxis=dict(range=[0, 1]),
            template="plotly_white", height=420,
        )
    else:
        import numpy as np
        x = np.arange(len(keys))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x - w/2, vals_a, w, label=labels[0], color="#4C72B0")
        ax.bar(x + w/2, vals_b, w, label=labels[1], color="#DD8452")
        ax.set_xticks(x); ax.set_xticklabels(keys)
        ax.set_ylim(0, 1); ax.set_title(title); ax.legend(); fig.tight_layout()
    return fig


# ── lr comparison bar chart ──────────────────

def plot_lr_comparison(lr_vals, scores, metric="AUC-PR", title="Learning Rate Comparison", xlabel="learning_rate"):
    labels = [str(lr) for lr in lr_vals]
    if _PLOTLY:
        fig = go.Figure(go.Bar(x=labels, y=scores, marker_color="#4C72B0"))
        fig.update_layout(
            title=title, xaxis_title=xlabel,
            yaxis_title=metric, yaxis=dict(rangemode="tozero"),
            template="plotly_white", height=380,
        )
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(labels, scores, color="#4C72B0")
        ax.set_ylim(bottom=0)
        ax.set_xlabel(xlabel); ax.set_ylabel(metric)
        ax.set_title(title); fig.tight_layout()
    return fig
