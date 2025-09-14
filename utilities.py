import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def visualize_classifier(classifier, X, y, title=None, save_path=None, show=False):
    X = np.asarray(X)
    y = np.asarray(y)
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 500),
        np.linspace(y_min, y_max, 500)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    try:
        Z = classifier.predict(grid)
    except Exception:
        # Some classifiers require probability or decision_function first
        Z = classifier.predict(grid)
    Z = Z.reshape(xx.shape)

    # Build color maps (auto from unique labels)
    classes = np.unique(y)
    n = len(classes)
    # base color maps
    bg_cmap = ListedColormap(plt.cm.Pastel1.colors[:max(n, 3)])
    pt_cmap = ListedColormap(plt.cm.Set1.colors[:max(n, 3)])

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, Z, alpha=0.6, cmap=bg_cmap)
    for cls in classes:
        plt.scatter(X[y == cls, 0], X[y == cls, 1], s=28, edgecolors='k', label=f"class {cls}")
    plt.xlabel("x1")
    plt.ylabel("x2")
    if title:
        plt.title(title)
    plt.legend(loc="best", fontsize=8)
    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close()