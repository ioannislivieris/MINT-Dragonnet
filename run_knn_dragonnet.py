"""
Demo script for KNNDragonNet

- Load training / testing data from Data/train.npz and Data/test.npz
- Train a KNNDragonNet model
- Evaluate using ATE error and PEHE
"""

import os
import random
import warnings
import numpy as np
from utils.metrics import PEHE, ATE
from models.knn_dragonnet import KNNDragonNet

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
warnings.filterwarnings("ignore")

SEED = 42
DATA_DIR = "Data"
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


# -----------------------------------------------------------------------------
# Data Loading
# -----------------------------------------------------------------------------
def load_dataset(path: str):
    """Load dataset from a NumPy .npz file."""
    data = np.load(path)
    return data["X"], data["T"], data["Y"], data["potential_Y"]


trainX, trainT, trainY, train_potential_Y = load_dataset(
    os.path.join(DATA_DIR, "train_v2.npz")
)
testX, testT, testY, test_potential_Y = load_dataset(os.path.join(DATA_DIR, "test_v2.npz"))

print("[INFO] Dataset loaded successfully")
print(f"[INFO] Training samples : {trainX.shape[0]}")
print(f"[INFO] Testing samples  : {testX.shape[0]}")

K = [7, 11, 15]
distance_metrics = ["euclidean", "cityblock", "chebyshev"]
epochs_adam = 10
epochs_sgd = 30
rep_layers = (200, 200, 200)
hyp_layers = (100, 100)

results = []
for k in K:
    for metric in distance_metrics:
        print(f"\n[INFO] Training KNNDragonNet with metric: {metric}")
        # -----------------------------------------------------------------------------
        # Model Configuration and Training
        # -----------------------------------------------------------------------------
        model = KNNDragonNet(
            rep_layers=rep_layers,  # shared representation width
            hyp_layers=hyp_layers,  # outcome head width
            reg_l2=0.01,  # L2 regularisation on hypothesis heads
            targeted_reg=True,  # use targeted regularisation loss
            ratio=1.0,  # targeted reg coefficient
            k=7,  # k-NN neighbourhood sizes
            metric=metric,  # distance_metrics=["euclidean", "cityblock", "chebyshev"],
            epochs_adam=epochs_adam,
            epochs_sgd=epochs_sgd,
            lr_adam=1e-3,
            lr_sgd=1e-5,
            patience_sgd=40,
        )

        model.fit(X=trainX, t=trainT, y=trainY)
        # -----------------------------------------------------------------------------
        # Prediction
        # -----------------------------------------------------------------------------
        predictions = model.predict(X=testX)

        predicted_potential_outcomes = np.column_stack(
            [predictions["y0_hat"], predictions["y1_hat"]]
        )

        # -----------------------------------------------------------------------------
        # Evaluation
        # -----------------------------------------------------------------------------
        true_ate = (test_potential_Y[:, 1] - test_potential_Y[:, 0]).mean()
        ate_error = ATE(test_potential_Y, predicted_potential_outcomes)
        pehe_score = PEHE(test_potential_Y, predicted_potential_outcomes)

        print("\n[RESULTS]")
        print(f"True ATE     : {true_ate:.3f}")
        print(f"ATE Error    : {ate_error:.3f}")
        print(f"PEHE         : {pehe_score:.3f}")

        results.append(
            {
                "metric": metric,
                "k": k,
                "true_ate": true_ate,
                "ate_error": ate_error,
                "pehe_score": pehe_score,
            }
        )

# %%
from models.mint_dragonnet import MINTDragonNet
model = MINTDragonNet(
    rep_layers=rep_layers,  # shared representation width
    hyp_layers=hyp_layers,  # outcome head width
    reg_l2=0.01,  # L2 regularisation on hypothesis heads
    targeted_reg=True,  # use targeted regularisation loss
    ratio=1.0,  # targeted reg coefficient
    k=K,  # k-NN neighbourhood sizes
    distance_metrics=distance_metrics,  # distance_metrics=["euclidean", "cityblock", "chebyshev"],
    mi_k=11,  # k for ennemi mutual-info estimation
    top_m=1,  # kNN features selected per arm
    epochs_adam=epochs_adam,
    epochs_sgd=epochs_sgd,
    lr_adam=1e-3,
    lr_sgd=1e-5,
    patience_sgd=40,
)
model.fit(X=trainX, t=trainT, y=trainY)

# -----------------------------------------------------------------------------
# Prediction
# -----------------------------------------------------------------------------
predictions = model.predict(X=testX)

predicted_potential_outcomes = np.column_stack(
    [predictions["y0_hat"], predictions["y1_hat"]]
)

# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
true_ate = (test_potential_Y[:, 1] - test_potential_Y[:, 0]).mean()
ate_error = ATE(test_potential_Y, predicted_potential_outcomes)
pehe_score = PEHE(test_potential_Y, predicted_potential_outcomes)
results.append(
    {
        "metric": 'MINT',
        "k": 'MINT',
        "true_ate": true_ate,
        "ate_error": ate_error,
        "pehe_score": pehe_score,
    }
)
print("\n[RESULTS]")
print(f"True ATE     : {true_ate:.3f}")
print(f"ATE Error    : {ate_error:.3f}")
print(f"PEHE         : {pehe_score:.3f}")


# %%
import matplotlib.pyplot as plt

# Extract values
labels = [f"{res['metric']}\n(k={res['k']})" for res in results]
ate_errors = [res["ate_error"] for res in results]
pehe_scores = [res["pehe_score"] for res in results]

# Plotting results
plt.figure(figsize=(14, 6))

# ATE Error plot
plt.subplot(1, 2, 1)
plt.bar(labels, ate_errors)
plt.title("ATE Error by Distance Metric and k")
plt.ylabel("ATE Error")
plt.xticks(rotation=45, ha="right")

# PEHE Score plot
plt.subplot(1, 2, 2)
plt.bar(labels, pehe_scores)
plt.title("PEHE Score by Distance Metric and k")
plt.ylabel("PEHE Score")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()
plt.show()
