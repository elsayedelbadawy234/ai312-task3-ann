"""
AI312 - Computational Intelligence
Assignment (5) Mini project - Task (3): ANN in AI applications
Row chosen: MLP classification / Pattern recognition / Handwritten digit recognition

Trains a scikit-learn MLPClassifier on the bundled 8x8 handwritten-digits
dataset (UCI Optical Recognition of Handwritten Digits, 1797 samples).
Two architectures are compared. All figures and metrics are written to the
current directory.

Run:  python3 ann_digit_classifier.py
"""

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, log_loss)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# ----------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------
digits = load_digits()
X, y = digits.data, digits.target
X = X / 16.0                      # pixel values 0..16 -> 0..1
X = StandardScaler().fit_transform(X)   # zero mean, unit variance per pixel

# stratified 80/20 split: the test set is never seen during training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

# ----------------------------------------------------------------------
# 2. Models: one wide hidden layer vs one narrow hidden layer
# ----------------------------------------------------------------------
ARCHITECTURES = {
    "wide": dict(hidden_layer_sizes=(128,)),
    "narrow": dict(hidden_layer_sizes=(16,)),
}

results, models, histories = {}, {}, {}
for name, arch in ARCHITECTURES.items():
    clf = MLPClassifier(
        hidden_layer_sizes=arch["hidden_layer_sizes"],
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        batch_size=32,
        max_iter=500,
        early_stopping=True,        # holds out 15% of the training set
        validation_fraction=0.15,
        n_iter_no_change=20,        # stop after 20 epochs without improvement
        tol=1e-4,
        random_state=RANDOM_STATE,
    )
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    y_pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)

    results[name] = {
        "hidden_layers": str(arch["hidden_layer_sizes"]),
        "n_params": int(sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_)),
        "epochs_run": int(clf.n_iter_),
        "train_seconds": round(train_seconds, 3),
        "test_accuracy": round(float(acc), 4),
        "test_log_loss": round(float(log_loss(y_test, proba)), 4),
        "train_accuracy": round(float(clf.score(X_train, y_train)), 4),
        "n_test_errors": int((y_pred != y_test).sum()),
    }
    models[name] = clf
    histories[name] = {"loss": list(clf.loss_curve_),
                       "val": list(clf.validation_scores_) if clf.validation_scores_ else []}

    print(f"[{name}] hidden={arch['hidden_layer_sizes']} "
          f"epochs={clf.n_iter_} time={train_seconds:.2f}s "
          f"test_acc={acc:.4f} errors={(y_pred != y_test).sum()}")

best = "wide"
y_pred = models[best].predict(X_test)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=3,
                               output_dict=True, zero_division=0)
results[best]["per_class"] = {
    str(k): {"precision": round(v["precision"], 4),
             "recall": round(v["recall"], 4),
             "f1": round(v["f1-score"], 4),
             "support": int(v["support"])}
    for k, v in report.items() if k.isdigit()
}

# ----------------------------------------------------------------------
# 3. Figures
# ----------------------------------------------------------------------
# (a) sample digits
fig, axes = plt.subplots(2, 8, figsize=(10, 3))
for ax, img, label in zip(axes.ravel(), digits.images[:16], digits.target[:16]):
    ax.imshow(img, cmap="gray_r")
    ax.set_title(f"label {label}", fontsize=8)
    ax.axis("off")
fig.suptitle("Sample images from load_digits (8x8 pixels)", fontsize=10)
fig.tight_layout()
fig.savefig("fig_samples.png", dpi=200)
plt.close(fig)

# (b) loss curves
fig, ax = plt.subplots(figsize=(7, 4))
for name in ARCHITECTURES:
    ax.plot(range(1, len(histories[name]["loss"]) + 1), histories[name]["loss"],
            label=f"{name} {ARCHITECTURES[name]['hidden_layer_sizes']} - training loss")
    ax.plot(range(1, len(histories[name]["val"]) + 1), histories[name]["val"],
            linestyle="--", label=f"{name} - validation accuracy")
ax.set_xlabel("epoch")
ax.set_ylabel("loss  /  accuracy")
ax.set_title("Training loss and validation accuracy per epoch")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig_loss.png", dpi=200)
plt.close(fig)

# (c) confusion matrix
fig, ax = plt.subplots(figsize=(6.2, 5.4))
ConfusionMatrixDisplay(cm, display_labels=range(10)).plot(ax=ax, cmap="Blues",
                                                          colorbar=True, values_format="d")
ax.set_title(f"Confusion matrix, {best} MLP, test set (n={len(y_test)})", fontsize=10)
fig.tight_layout()
fig.savefig("fig_confusion.png", dpi=200)
plt.close(fig)

# (d) architecture comparison
fig, ax = plt.subplots(figsize=(6, 3.6))
names = list(results)
accs = [results[n]["test_accuracy"] * 100 for n in names]
times = [results[n]["train_seconds"] for n in names]
bars = ax.bar(names, accs, color=["#2b6cb0", "#718096"], width=0.5)
for b, a, t in zip(bars, accs, times):
    ax.text(b.get_x() + b.get_width() / 2, a + 0.3, f"{a:.2f}%\n{t:.2f}s",
            ha="center", fontsize=8)
ax.set_ylim(80, 102)
ax.set_ylabel("test accuracy (%)")
ax.set_title("Effect of hidden-layer size on accuracy and training time")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("fig_arch.png", dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------
# 4. Control experiment: the same wide network without early stopping
# ----------------------------------------------------------------------
ctrl = MLPClassifier(hidden_layer_sizes=(128,), activation="relu", solver="adam",
                     learning_rate_init=1e-3, batch_size=32, max_iter=200,
                     early_stopping=False, random_state=RANDOM_STATE)
t0 = time.perf_counter()
ctrl.fit(X_train, y_train)
ctrl_seconds = time.perf_counter() - t0
results["wide_no_early_stopping"] = {
    "hidden_layers": "(128,)",
    "n_params": int(sum(w.size for w in ctrl.coefs_) + sum(b.size for b in ctrl.intercepts_)),
    "epochs_run": int(ctrl.n_iter_),
    "train_seconds": round(ctrl_seconds, 3),
    "train_accuracy": round(float(ctrl.score(X_train, y_train)), 4),
    "test_accuracy": round(float(ctrl.score(X_test, y_test)), 4),
    "final_train_loss": round(float(ctrl.loss_curve_[-1]), 5),
    "n_test_errors": int((ctrl.predict(X_test) != y_test).sum()),
}
print("[control]", results["wide_no_early_stopping"])

with open("metrics.json", "w") as fh:
    json.dump(results, fh, indent=2)

print(json.dumps(results, indent=2))
