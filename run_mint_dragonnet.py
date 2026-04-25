"""
Demo script for CausalSiamese

- Load training / testing data from Data/train.npz and Data/test.npz
- Train a CausalSiamese model
- Evaluate using ATE error and PEHE
"""
import os
import random
import warnings
import numpy as np
from utils.metrics import PEHE, ATE
from models.mint_dragonnet import MINTDragonNet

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
    os.path.join(DATA_DIR, "train.npz")
)
testX, testT, testY, test_potential_Y = load_dataset(os.path.join(DATA_DIR, "test.npz"))

print("[INFO] Dataset loaded successfully")
print(f"[INFO] Training samples : {trainX.shape[0]}")
print(f"[INFO] Testing samples  : {testX.shape[0]}")

# -----------------------------------------------------------------------------
# Model Configuration and Training
# -----------------------------------------------------------------------------
model = MINTDragonNet(
    rep_layers=(200, 200, 200),  # shared representation width
    hyp_layers=(100, 100),       # outcome head width
    reg_l2=0.01,            # L2 regularisation on hypothesis heads
    targeted_reg=True,      # use targeted regularisation loss
    ratio=1.0,              # targeted reg coefficient
    k=[7, 11, 15],          # k-NN neighbourhood sizes
    distance_metrics=["euclidean", "cityblock", "chebyshev"],
    mi_k=11,                # k for ennemi mutual-info estimation
    top_m=1,                # kNN features selected per arm
    epochs_adam=100,
    epochs_sgd=300,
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