"""
Decision Boundaries: what a classifier has actually learned.

A classifier does not store the data, it draws a line between the classes. In two dimensions that
line can be drawn on top of the points, and the picture says more than any accuracy number: you can
see immediately whether the boundary is too simple, about right, or fitting individual points.

This file trains four classifiers on the same two-moon dataset and draws each boundary.

Run:  python decision_boundary.py
"""

from pathlib import Path

import numpy as np

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# save the figures next to this file, wherever it is run from, so they never end up in a
# random folder when the script is started from another working directory
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


def make_grid(x, resolution=300):
    """A fine grid of points covering the data, used to colour the whole plane."""
    pad = 0.6
    x_min, x_max = x[:, 0].min() - pad, x[:, 0].max() + pad
    y_min, y_max = x[:, 1].min() - pad, x[:, 1].max() + pad
    gx, gy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    return gx, gy, np.column_stack([gx.ravel(), gy.ravel()])


def accuracy(model, x, y):
    return float((model.predict(x) == y).mean())


def main():
    # two interleaving half-circles: the classic example where a straight line cannot work
    x, y = make_moons(n_samples=400, noise=0.30, random_state=RANDOM_STATE)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.35, stratify=y, random_state=RANDOM_STATE
    )

    print("dataset: two interleaving half-circles, 400 points, 2 classes")
    print("training points:", x_train.shape[0], "   test points:", x_test.shape[0])
    print()

    models = {
        "Logistic Regression": LogisticRegression(),
        "k-NN (k = 1)": KNeighborsClassifier(n_neighbors=1),
        "k-NN (k = 25)": KNeighborsClassifier(n_neighbors=25),
        "Decision Tree (depth 5)": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "SVM, RBF kernel": SVC(kernel="rbf", gamma=2.0),
    }

    print(f"{'model':>26}{'train acc':>12}{'test acc':>11}   the boundary")
    print("-" * 78)

    fitted = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        train_acc = accuracy(model, x_train, y_train)
        test_acc = accuracy(model, x_test, y_test)
        fitted[name] = (model, train_acc, test_acc)

        gap = train_acc - test_acc
        if train_acc >= 0.95 and gap >= 0.05:
            note = "wiggly, memorises single points (overfitting)"
        elif test_acc < 0.88:
            note = "test accuracy is low: the boundary misses the shape"
        else:
            note = "smooth, and it follows the shape of the data"

        print(f"{name:>26}{train_acc:>12.3f}{test_acc:>11.3f}   {note}")

    print()
    print("The k = 1 neighbour model scores a perfect 1.000 on the training data and has the worst")
    print("test score of the five. It is not learning the shape of the moons, it is memorising the")
    print("individual points, and the noise that sits on each one goes with them.")
    print("The linear model has the opposite problem: no amount of training will let one straight")
    print("line separate two interleaving crescents, so it lands around 0.87 and stops there.")

    # ---- figures ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        gx, gy, grid_points = make_grid(x)
        cmap_background = ListedColormap(["#d9e4f5", "#f7e2d0"])

        fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
        for ax, (name, (model, train_acc, test_acc)) in zip(axes.ravel(), fitted.items()):
            z = model.predict(grid_points).reshape(gx.shape)
            ax.contourf(gx, gy, z, alpha=0.55, cmap=cmap_background, levels=1)
            ax.contour(gx, gy, z, colors="black", linewidths=0.8, levels=1)
            ax.scatter(x_train[:, 0], x_train[:, 1], c=y_train, s=14, cmap="coolwarm",
                       edgecolor="k", linewidth=0.3)
            ax.set_title(f"{name}\ntrain {train_acc:.2f} / test {test_acc:.2f}", fontsize=9)
            ax.grid(alpha=0.2)

        axes.ravel()[-1].axis("off")
        fig.suptitle("Decision boundaries on the same data", y=0.98)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "01_decision_boundaries.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        # how k changes the boundary
        ks = [1, 5, 15, 45]
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharex=True, sharey=True)
        for ax, k in zip(axes, ks):
            model = KNeighborsClassifier(n_neighbors=k).fit(x_train, y_train)
            z = model.predict(grid_points).reshape(gx.shape)
            ax.contourf(gx, gy, z, alpha=0.55, cmap=cmap_background, levels=1)
            ax.contour(gx, gy, z, colors="black", linewidths=0.8, levels=1)
            ax.scatter(x_train[:, 0], x_train[:, 1], c=y_train, s=10, cmap="coolwarm",
                       edgecolor="k", linewidth=0.25)
            ax.set_title(f"k = {k}   test {accuracy(model, x_test, y_test):.2f}", fontsize=9)
            ax.grid(alpha=0.2)
        fig.suptitle("The same model, four different values of k", y=1.02)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "02_knn_k.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        print()
        print(f"figures saved in {FIG_DIR.resolve()}")
    except ImportError:
        print()
        print("matplotlib is not installed, so the figures were skipped.")


if __name__ == "__main__":
    main()
