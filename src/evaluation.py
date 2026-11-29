"""Held-out image-level metrics. Positive class=defective, larger scores=anomalous."""
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix,
                             roc_curve, precision_recall_curve)


def evaluate_scores(labels, scores, threshold):
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    if len(labels) != len(scores) or set(np.unique(labels)) != {0, 1}:
        raise ValueError('Evaluation needs aligned scores and both normal/defective labels')
    if not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError('Nonfinite score or threshold')
    predicted = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    metrics = dict(auroc=float(roc_auc_score(labels, scores)),
                   average_precision=float(average_precision_score(labels, scores)),
                   accuracy=float(accuracy_score(labels, predicted)),
                   precision=float(precision_score(labels, predicted, zero_division=0)),
                   recall=float(recall_score(labels, predicted, zero_division=0)),
                   f1=float(f1_score(labels, predicted, zero_division=0)),
                   tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), count=len(labels))
    curves = dict(fpr=fpr.tolist(), tpr=tpr.tolist(), precision=precision.tolist(), recall=recall.tolist())
    return metrics, curves


def generate_figures(metrics, curves, summary, destination, root=None, manifest=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'figure.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False})
    macro = metrics.groupby('experiment')[['auroc', 'average_precision', 'f1', 'accuracy']].mean()
    ax = macro.plot.bar(figsize=(10, 5), ylim=(0, 1), rot=15)
    ax.set_title('MVTec AD: equal-weight category macro averages')
    ax.set_ylabel('Metric')
    ax.figure.tight_layout()
    ax.figure.savefig(destination/'model_comparison.png')
    plt.close(ax.figure)
    dist = summary['categories']
    categories = list(dist)
    fig, ax = plt.subplots(figsize=(12, 5))
    bottom = np.zeros(len(categories))
    for kind in ('train_normal', 'test_normal', 'test_defective'):
        vals = np.asarray([dist[c][kind] for c in categories])
        ax.bar(categories, vals, bottom=bottom, label=kind)
        bottom += vals
    ax.tick_params(axis='x', labelrotation=50)
    ax.set_ylabel('Images')
    ax.set_title('Validated complete dataset distribution')
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination/'dataset_distribution.png')
    plt.close(fig)
    matrix = metrics.pivot(index='category', columns='experiment', values='auroc')
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix.values, vmin=0, vmax=1, cmap='Blues')
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=20)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f'{matrix.iloc[i,j]:.3f}', ha='center', va='center',
                    color='white' if matrix.iloc[i,j] > .65 else 'black')
    ax.set_title('Image-level AUROC by category and experiment')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(destination/'category_auroc.png')
    plt.close(fig)
    for category in categories:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for experiment in metrics.experiment.unique():
            curve = curves[f'{experiment}/{category}']
            axes[0].plot(curve['fpr'], curve['tpr'], label=experiment)
            axes[1].plot(curve['recall'], curve['precision'], label=experiment)
        axes[0].plot([0, 1], [0, 1], '--', color='gray')
        axes[0].set(xlabel='False positive rate', ylabel='True positive rate', title=f'{category}: ROC')
        axes[1].set(xlabel='Recall', ylabel='Precision', title=f'{category}: precision-recall')
        for ax in axes:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(destination/f'{category}_curves.png')
        plt.close(fig)
        count = metrics.experiment.nunique()
        fig, axes = plt.subplots(1, count, figsize=(3.25*count, 3.5), squeeze=False)
        axes = axes.ravel()
        for ax, (_, row) in zip(axes, metrics[metrics.category == category].iterrows()):
            matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
            ax.imshow(matrix, cmap='Blues')
            ax.set(title=row.experiment, xlabel='Predicted', ylabel='Actual')
            ax.set_xticks([0, 1], ['Normal', 'Defect'])
            ax.set_yticks([0, 1], ['Normal', 'Defect'])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i,j]), ha='center', va='center', color='orange')
        fig.suptitle(category)
        fig.tight_layout()
        fig.savefig(destination/f'{category}_confusion.png')
        plt.close(fig)
    if root and manifest:
        from src.preprocessing import load_rgb
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        examples = []
        for category in categories[:6]:
            for label in (0, 1):
                examples.append(next(r for r in manifest if r['category'] == category
                                     and r['split'] == 'test' and r['label'] == label))
        for ax, row in zip(axes.flat, examples):
            ax.imshow(load_rgb(Path(root)/row['path']))
            ax.set_title(f"{row['category']}: {row['defect_type']}")
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(destination/'actual_examples.png')
        plt.close(fig)
