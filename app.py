"""
AI312 - Computational Intelligence
Assignment (5) Mini project - Task (3): ANN in AI applications
Interactive demo: handwritten digit recognition with a multilayer perceptron.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

The dataset ships with scikit-learn, so nothing is downloaded. The model is
trained once per architecture choice and cached for the rest of the session.
"""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

st.set_page_config(page_title="Digit recognition with an MLP",
                   page_icon="🔢", layout="wide")


# ----------------------------------------------------------------------
# Data and model, cached so they are built once
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data():
    """Bundled 8x8 digits, scaled exactly as in the report, plus the split."""
    digits = load_digits()
    raw = digits.data.astype(float)                  # 0..16 intensities
    scaler = StandardScaler().fit(raw / 16.0)
    X = scaler.transform(raw / 16.0)
    y = digits.target

    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.20, random_state=RANDOM_STATE, stratify=y)

    return {
        "X_train": X[idx_train], "X_test": X[idx_test],
        "y_train": y[idx_train], "y_test": y[idx_test],
        "images_test": digits.images[idx_test],      # 8x8 arrays, for display
        "images_all": digits.images,
        "scaler": scaler,
    }


@st.cache_resource(show_spinner=False)
def train_model(hidden_units):
    """Train the MLP for one hidden-layer size and measure it on the test set."""
    data = load_data()
    model = MLPClassifier(
        hidden_layer_sizes=(hidden_units,),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        batch_size=32,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        tol=1e-4,
        random_state=RANDOM_STATE,
    )
    t0 = time.perf_counter()
    model.fit(data["X_train"], data["y_train"])
    seconds = time.perf_counter() - t0

    y_pred = model.predict(data["X_test"])
    proba = model.predict_proba(data["X_test"])
    return {
        "model": model,
        "test_accuracy": float(accuracy_score(data["y_test"], y_pred)),
        "train_accuracy": float(model.score(data["X_train"], data["y_train"])),
        "log_loss": float(log_loss(data["y_test"], proba)),
        "confusion": confusion_matrix(data["y_test"], y_pred),
        "n_params": int(sum(w.size for w in model.coefs_)
                        + sum(b.size for b in model.intercepts_)),
        "epochs": int(model.n_iter_),
        "seconds": seconds,
        "loss_curve": list(model.loss_curve_),
        "val_curve": list(model.validation_scores_ or []),
    }


def predict_pixels(pixels, run):
    """Classify one 8x8 grid of raw intensities (0 to 16)."""
    data = load_data()
    flat = np.asarray(pixels, dtype=float).reshape(1, -1) / 16.0
    proba = run["model"].predict_proba(data["scaler"].transform(flat))[0]
    return int(np.argmax(proba)), proba


# ----------------------------------------------------------------------
# Presentation helpers
# ----------------------------------------------------------------------
def show_digit(pixels, width=190):
    """Draw an 8x8 grid large enough to see, keeping the pixel blocks square."""
    big = np.kron(np.asarray(pixels, dtype=float), np.ones((9, 9)))
    st.image(np.clip(big / 16.0, 0.0, 1.0), width=width, clamp=True)


def show_probabilities(proba):
    frame = pd.DataFrame({"digit": [str(i) for i in range(10)],
                          "probability": np.round(proba, 4)})
    st.bar_chart(frame, x="digit", y="probability", height=240, color="#2b6cb0")


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
st.sidebar.title("Model")
hidden_units = st.sidebar.selectbox(
    "Hidden layer size", options=[16, 128], index=1,
    help="128 units is the model reported in the report, 16 units is the "
         "smaller comparison architecture.")
run = train_model(hidden_units)
data = load_data()

st.sidebar.caption(
    f"Trained on the fly: {run['n_params']} weights, {run['epochs']} epochs, "
    f"{run['seconds']:.2f} s. Dataset: 1797 handwritten digits of 8x8 pixels, "
    "bundled with scikit-learn. Split: 1437 train, 360 test, stratified."
)

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("Handwritten digit recognition with a multilayer perceptron")
st.caption(
    "AI312 Computational Intelligence, Assignment (5) Mini project, Task (3). "
    f"Network: 64 inputs, {hidden_units} ReLU hidden units, 10-way softmax."
)

n_test = len(data["y_test"])
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Test accuracy", f"{100 * run['test_accuracy']:.2f}%")
col_b.metric("Test errors", f"{int(round((1 - run['test_accuracy']) * n_test))} of {n_test}")
col_c.metric("Train accuracy", f"{100 * run['train_accuracy']:.2f}%")
col_d.metric("Test log loss", f"{run['log_loss']:.3f}")

tab_pick, tab_draw, tab_perf = st.tabs(
    ["Pick a test digit", "Draw a digit", "Model performance"])

# ----------------------------------------------------------------------
# Tab 1: classify one of the held-out test digits
# ----------------------------------------------------------------------
with tab_pick:
    st.write("Choose one of the 360 digits the model never saw during training.")
    if "sample_index" not in st.session_state:
        st.session_state.sample_index = 0

    if st.button("Random test digit"):
        st.session_state.sample_index = int(np.random.randint(0, n_test))

    index = int(st.number_input("Test sample number", min_value=0,
                                max_value=n_test - 1, step=1,
                                key="sample_index"))
    true_label = int(data["y_test"][index])

    left, right = st.columns([1, 2])
    with left:
        show_digit(data["images_test"][index])
        st.caption(f"True label: **{true_label}**")
    with right:
        predicted, proba = predict_pixels(data["images_test"][index], run)
        if predicted == true_label:
            st.success(f"Predicted **{predicted}**, true label **{true_label}**. Correct.")
        else:
            st.error(f"Predicted **{predicted}**, true label **{true_label}**. Wrong.")
        st.write("Per-class probabilities")
        show_probabilities(proba)

# ----------------------------------------------------------------------
# Tab 2: draw a digit on an 8x8 grid
# ----------------------------------------------------------------------
with tab_draw:
    st.write("Set the brightness of each of the 64 cells, from 0 (white) to 16 (black), "
             "or load a test digit into the grid and edit it.")

    if "pad" not in st.session_state:
        st.session_state.pad = data["images_test"][0].astype(int)
        st.session_state.pad_version = 0

    c1, c2 = st.columns([1, 3])
    with c1:
        if st.button("Load a random test digit"):
            st.session_state.pad = data["images_all"][
                int(np.random.randint(0, len(data["images_all"])))].astype(int)
            st.session_state.pad_version += 1
        if st.button("Clear the grid"):
            st.session_state.pad = np.zeros((8, 8), dtype=int)
            st.session_state.pad_version += 1

    edited = st.data_editor(
        pd.DataFrame(st.session_state.pad),
        key=f"pad_editor_{st.session_state.pad_version}",
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(
            label=f"c{c}", min_value=0, max_value=16, step=1, width="small")
            for c in range(8)},
    )
    st.session_state.pad = edited.to_numpy()

    left, right = st.columns([1, 2])
    with left:
        st.write("Your drawing")
        show_digit(edited.to_numpy())
    with right:
        if edited.to_numpy().sum() == 0:
            st.info("The grid is empty. Raise some cells above 0 to get a prediction.")
        else:
            predicted, proba = predict_pixels(edited.to_numpy(), run)
            st.success(f"Predicted digit: **{predicted}** "
                       f"(probability {100 * proba[predicted]:.1f}%)")
            show_probabilities(proba)

# ----------------------------------------------------------------------
# Tab 3: measured performance
# ----------------------------------------------------------------------
with tab_perf:
    st.write("All numbers below are measured when the app starts, on the 360 digits "
             "held out of training. Nothing here is hard-coded.")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        image = ax.imshow(run["confusion"], cmap="Blues")
        ax.set_xlabel("predicted digit")
        ax.set_ylabel("true digit")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_title("Confusion matrix, test set", fontsize=10)
        for i in range(10):
            for j in range(10):
                value = int(run["confusion"][i, j])
                if value:
                    ax.text(j, i, str(value), ha="center", va="center", fontsize=7,
                            color="white" if value > run["confusion"].max() / 2 else "black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        ax.plot(range(1, len(run["loss_curve"]) + 1), run["loss_curve"],
                label="training loss")
        if run["val_curve"]:
            ax.plot(range(1, len(run["val_curve"]) + 1), run["val_curve"],
                    linestyle="--", label="validation accuracy")
        ax.set_xlabel("epoch")
        ax.set_title("Training loss and validation accuracy", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.write("Per-class scores on the test set")
    matrix = run["confusion"]
    rows = []
    for digit in range(10):
        tp = int(matrix[digit, digit])
        support = int(matrix[digit].sum())
        predicted_as = int(matrix[:, digit].sum())
        rows.append({
            "digit": digit,
            "precision": round(tp / predicted_as, 3) if predicted_as else 0.0,
            "recall": round(tp / support, 3) if support else 0.0,
            "test samples": support,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.caption(
        "Architecture: 64 inputs, "
        f"{hidden_units} ReLU hidden units, 10-way softmax, Adam with learning rate "
        "1e-3, batch 32, early stopping on a 15% internal validation split. "
        f"Measured test accuracy: {100 * run['test_accuracy']:.2f}%."
    )
