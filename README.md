# MINT-DragonNet: Modified DragonNet with Informative k-NN Features

This repository contains the PyTorch implementation of **MINT-DragonNet**, a causal inference model that augments the DragonNet architecture with mutually-informed nearest-neighbour outcome features, enabling more accurate estimation of individual and average treatment effects from observational data.

> **Published in:** *Neural Computing and Applications*, Springer, 2024

---

## Table of Contents

- [Overview](#overview)
- [Model Architecture](#model-architecture)
  - [MINT Feature Extraction](#mint-feature-extraction)
  - [Modified DragonNet](#modified-dragonnet)
  - [Loss Function](#loss-function)
- [Training Procedure](#training-procedure)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Data Format](#data-format)
- [Usage](#usage)
- [Hyperparameters](#hyperparameters)
- [Evaluation Metrics](#evaluation-metrics)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## Overview

Estimating individual treatment effects from observational data requires models that can accurately predict counterfactual outcomes — outcomes that were never observed. Standard neural approaches such as DragonNet learn powerful shared representations but make no direct use of outcome information from similar individuals in the training set.

**MINT-DragonNet** addresses this by:

- Applying the **Mutual Information-based Neighbor Selection (MINT)** method to identify, for each instance, the most informative k-NN configuration (choice of *k* and distance metric) separately for the control and treatment groups
- Concatenating the selected neighbour outcome averages **Ȳ(0)** and **Ȳ(1)** with the DragonNet representation layer, providing the outcome heads with direct, information-theoretically grounded auxiliary signals
- Jointly estimating the **propensity score** ĝ(**x**) through the model's three-headed architecture, in the same manner as the original DragonNet
- Optionally applying **targeted regularisation** to further reduce bias in the treatment effect estimates

This approach differs from vanilla k-NN imputation by selecting the neighbourhood configuration that maximises mutual information with the observed outcome on each treatment arm, rather than fixing *k* and the distance metric by hand.

---

## Model Architecture

### MINT Feature Extraction

For each training instance **x**ᵢ, MINT computes average neighbour outcomes across a grid of candidate neighbourhood sizes *L_k* and distance metrics *L_Dist*:

$$\overline{y}^{(t)}_{k, Dist}(\mathbf{x}_i) = \frac{1}{k} \sum_{j \in \mathcal{S}_t} y_j, \quad t \in \{0, 1\}$$

where $\mathcal{S}_t$ is the set of indices of the *k* nearest neighbours of **x**ᵢ in group *t*, according to distance *Dist*.

Among all (*k*, *Dist*) combinations, **Procedure 2 (MINT vector selection)** selects — independently per arm — the configuration whose average outcome vector shares the highest mutual information with the observed outcome **y** on the corresponding factual samples:

$$\overline{\mathbf{y}}^{(t)}_\text{MINT} = \underset{k,\, Dist}{\arg\max}\ \mathrm{MI}\!\left(\overline{\mathbf{y}}^{(t)}_{k,Dist}[\mathbf{t}=t],\ \mathbf{y}[\mathbf{t}=t]\right)$$

Mutual information is estimated using the *k*-nearest neighbour estimator of Kraskov et al., as implemented in the `ennemi` library.

### Modified DragonNet

The selected MINT vectors are integrated into DragonNet's three-headed architecture as follows:

| Component | Input | Output |
|-----------|-------|--------|
| **Shared representation** | Covariates **x** | Embedding **z** = Φ(**x**) |
| **Propensity head** | **z** | ĝ(**x**) = P(T=1\|X), scalar in [0, 1] |
| **Outcome head Ŷ(0)** | [**z** ‖ **Ȳ(0)**_MINT] | Predicted control outcome |
| **Outcome head Ŷ(1)** | [**z** ‖ **Ȳ(1)**_MINT] | Predicted treatment outcome |
| **Epsilon layer** | — | Trainable scalar for targeted regularisation |

The MINT vectors are **concatenated with the representation layer output** before being passed to each outcome head, giving the hypothesis heads access to outcome-informative neighbourhood information without interfering with the propensity estimation branch.

All layers use **ELU activations**. Both the representation network and the outcome heads have configurable depth and width via `rep_layers` and `hyp_layers`.

### Loss Function

The model supports two loss modes, selectable via the `targeted_reg` flag:

**DragonNet loss** (base):

$$\mathcal{L}_\text{DN} = \underbrace{\sum_i \left[(1-t_i)(y_i - \hat{y}^{(0)}_i)^2 + t_i(y_i - \hat{y}^{(1)}_i)^2\right]}_{\text{regression}} + \underbrace{\sum_i \mathrm{BCE}(t_i,\, \hat{g}_i)}_{\text{propensity}}$$

**Targeted regularisation loss** (default, `targeted_reg=True`):

$$\mathcal{L}_\text{TR} = \mathcal{L}_\text{DN} + \lambda \sum_i \left(y_i - \hat{y}_i - \varepsilon \cdot h_i\right)^2$$

where $h_i = \tfrac{t_i}{\hat{g}_i} - \tfrac{1-t_i}{1-\hat{g}_i}$ is the targeting term and $\varepsilon$ is a trainable scalar. L2 regularisation is applied to the weights of both outcome heads.

---

## Training Procedure

Training follows a two-phase strategy mirroring the original DragonNet paper:

1. **Adam warm-up** — a configurable number of epochs using the Adam optimiser to place the network in a stable region of the loss landscape, with early stopping on validation loss
2. **SGD fine-tuning** — the main training phase using SGD with Nesterov momentum, `ReduceLROnPlateau` scheduling, and early stopping on validation loss

At the end of training, the weights with the best validation loss from Phase 2 are restored (falling back to Phase 1 best weights if Phase 2 does not improve).

---

## Project Structure

```
.
├── models/
│   └── mint_dragonnet.py      # MINTDragonNet implementation (PyTorch)
├── utils/
│   └── metrics.py             # Evaluation metrics (PEHE, ATE)
├── run_mint_dragonnet.py      # Demo script — single run
├── requirements.txt           # Python dependencies
├── LICENSE
├── README.md
└── Data/                      # Data directory (not included)
    ├── train.npz
    └── test.npz
```

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Dependencies

```
torch
numpy
scikit-learn
scipy
pandas
tqdm
ennemi          # mutual-information estimation (recommended)
```

> If `ennemi` is not installed, MINT feature selection automatically falls back to Pearson correlation. Install it with:
> ```bash
> pip install ennemi
> ```

### Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## How to Run

```bash
python run_mint_dragonnet.py
```

---

## Data Format

The model expects NumPy `.npz` files with the following keys:

```python
{
    'X':           np.ndarray,  # Covariates,            shape (n, d)
    'T':           np.ndarray,  # Treatment indicator,   shape (n,), binary 0/1
    'Y':           np.ndarray,  # Observed outcome,      shape (n,), binary 0/1
    'potential_Y': np.ndarray   # Ground-truth outcomes, shape (n, 2)
                                # col 0: Y(0),  col 1: Y(1)
}
```

> `potential_Y` is required only for evaluation and is typically available in semi-synthetic benchmark settings (e.g., Synthetic, TWINS).

---

## Usage

### Basic usage

```python
from models.mint_dragonnet import MINTDragonNet
import numpy as np

# Load data
data = np.load('Data/train.npz')
X, T, Y = data['X'], data['T'], data['Y']

# Instantiate and train
model = MINTDragonNet(
    rep_layers=(200, 200, 200),
    hyp_layers=(100, 100),
    reg_l2=0.01,
    targeted_reg=True,
    ratio=1.0,
    k=[7, 11, 15],
    distance_metrics=["euclidean", "cityblock", "chebyshev"],
    mi_k=11,
    top_m=1,
    epochs_adam=100,
    epochs_sgd=300,
    lr_adam=1e-3,
    lr_sgd=1e-5,
    patience_sgd=40,
)
model.fit(X=X, t=T, y=Y)

# Predict
test = np.load('Data/test.npz')
predictions = model.predict(X=test['X'])

y0_hat  = predictions['y0_hat']   # Predicted Y(0),              shape (n_test,)
y1_hat  = predictions['y1_hat']   # Predicted Y(1),              shape (n_test,)
t_hat   = predictions['t_hat']    # Estimated propensity score,  shape (n_test,)
```

### Inspecting the selected MINT configuration

After fitting, the selected (*k*, distance) configurations for each arm are available as human-readable attributes:

```python
print(model.selected_ctrl_)   # e.g. ["k=7 euclidean"]
print(model.selected_trt_)    # e.g. ["k=11 cityblock"]
```

### Disabling targeted regularisation

```python
model = MINTDragonNet(targeted_reg=False, ...)
```

---

## Hyperparameters

### Architecture

| Parameter | Description | Default |
|-----------|-------------|---------|
| `rep_layers` | Widths of the shared representation layers | `(200, 200, 200)` |
| `hyp_layers` | Widths of the outcome hypothesis heads | `(100, 100)` |
| `reg_l2` | L2 weight decay applied to the outcome heads | `1e-2` |

### MINT feature selection

| Parameter | Description | Default |
|-----------|-------------|---------|
| `k` | List of candidate neighbourhood sizes | `[7, 11, 15]` |
| `distance_metrics` | List of candidate distance metrics (any accepted by `scipy.cdist`) | `["euclidean", "cityblock", "chebyshev"]` |
| `mi_k` | *k* for the `ennemi` mutual-information estimator | `11` |
| `top_m` | Number of kNN features selected per arm | `1` |

### Loss

| Parameter | Description | Default |
|-----------|-------------|---------|
| `targeted_reg` | Enable targeted regularisation loss | `True` |
| `ratio` | Targeted regularisation coefficient λ | `1.0` |

### Training

| Parameter | Description | Default |
|-----------|-------------|---------|
| `scale_X` | Standardise covariates before fitting | `True` |
| `validation_split` | Fraction of training data held out for validation | `0.2` |
| `batch_size` | Mini-batch size | `64` |
| `epochs_adam` | Phase-1 Adam warm-up epochs | `100` |
| `epochs_sgd` | Phase-2 SGD maximum epochs | `300` |
| `lr_adam` | Adam learning rate | `1e-3` |
| `lr_sgd` | SGD learning rate | `1e-5` |
| `momentum` | SGD momentum | `0.9` |
| `nesterov` | Nesterov momentum for SGD | `True` |
| `patience_adam` | Early-stopping patience for Phase 1 | `2` |
| `patience_sgd` | Early-stopping patience for Phase 2 | `40` |
| `lr_reduce_factor` | `ReduceLROnPlateau` reduction factor | `0.5` |
| `lr_reduce_patience` | `ReduceLROnPlateau` patience | `5` |
| `device` | `'cpu'`, `'cuda'`, or `None` (auto-detect) | `None` |

> **Tuning `k` and `distance_metrics`**: Expanding the candidate grid gives the MINT selector more configurations to choose from, at the cost of increased pre-processing time (O(n²) per configuration). The selected configuration is printed to stdout after fitting and exposed via `model.selected_ctrl_` and `model.selected_trt_`.

> **Tuning `top_m`**: Setting `top_m > 1` selects multiple kNN features per arm, which may help when no single configuration dominates. The outcome head input dimension grows by `top_m` per arm accordingly.

---

## Evaluation Metrics

### PEHE (Precision in Estimation of Heterogeneous Effect)

$$\text{PEHE} = \frac{1}{n} \sum_i \left[ \left( \tau(\mathbf{x}_i) - \hat{\tau}(\mathbf{x}_i) \right)^2 \right], \quad \tau(\mathbf{x}) = Y_1(\mathbf{x}) - Y_0(\mathbf{x})$$

```python
from utils.metrics import PEHE
pehe = PEHE(y_true=potential_outcomes, y_hat=predicted_outcomes)
```

### ATE Error

$$|\epsilon_{\text{ATE}}| = \left| \frac{1}{n} \sum_i (Y_1(\mathbf{x}_i) - Y_0(\mathbf{x}_i)) - \frac{1}{n} \sum_i (\hat{Y}_1(\mathbf{x}_i) - \hat{Y}_0(\mathbf{x}_i)) \right|$$

```python
from utils.metrics import ATE
ate_error = ATE(y_true=potential_outcomes, y_hat=predicted_outcomes)
```

---

## Citation

If you use this code, please cite:

```bibtex
@article{kiriakidou2024mutual,
  title={Mutual information-based neighbor selection method for causal effect estimation},
  author={Kiriakidou, Niki and Livieris, Ioannis E and Pintelas, Panagiotis},
  journal={Neural Computing and Applications},
  volume={36},
  number={16},
  pages={9141--9155},
  year={2024},
  publisher={Springer}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Contact

**Ioannis E. Livieris** — livieris@uop.gr

For questions or issues, please open an issue on the repository or contact the authors directly.