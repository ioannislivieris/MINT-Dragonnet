"""
MINT-DragonNet — PyTorch implementation
========================================
MINT = Modified dragonnet with INformaTive k-NN features

Architecture mirrors the original Keras code (Modified_DragonNet.py + kNearestNeighbors.py)
but is written entirely in PyTorch and wrapped in a scikit-learn-style API:

    model = MINTDragonNet(...)
    model.fit(X=trainX, t=trainT, y=trainY)
    predictions = model.predict(X=testX)

References
----------
Original Keras implementation provided in:
  - Modified_DragonNet.py
  - kNearestNeighbors.py
  - Loss.py
  - causal_siamese.py  (interface pattern)
"""

import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

try:
    from ennemi import pairwise_mi
    _ENNEMI_AVAILABLE = True
except ImportError:
    _ENNEMI_AVAILABLE = False
    warnings.warn(
        "ennemi is not installed — mutual-information selection will fall back "
        "to Pearson correlation. Install it with: pip install ennemi",
        stacklevel=2,
    )


# =============================================================================
# K-Nearest Neighbors outcome estimator (pure NumPy, mirrors kNearestNeighbors.py)
# =============================================================================

class _KNearestNeighbors:
    """
    Estimates counterfactual outcomes from a training pool using k-NN.

    Parameters
    ----------
    k        : list of int  — neighbourhood sizes to try
    metrics  : list of str  — distance metrics (any accepted by scipy.cdist)
    verbose  : bool
    """

    def __init__(self, k: List[int] = (10,), metrics: List[str] = ("euclidean",), verbose: bool = False):
        self._k       = list(k)
        self._metrics = list(metrics)
        self._verbose = verbose

    def fit(self, X: np.ndarray, T: np.ndarray, Y: np.ndarray) -> "_KNearestNeighbors":
        """Store the training reference pool."""
        self._X         = X
        self._T         = T.ravel()
        self._Y         = Y.ravel()
        self._distances = {}
        return self

    def _compute_distances(self, query: np.ndarray) -> None:
        """Compute pairwise distances between query rows and the training pool."""
        self._distances = {m: cdist(query, self._X, m) for m in self._metrics}
        self._query = query

    def get_estimated_outcomes(self, query: np.ndarray) -> np.ndarray:
        """
        For each row in *query* return estimated [Y0_k1_m1, Y0_k2_m1, ..., Y1_k1_m1, ...]

        Shape: (n_query, n_k * n_metrics * 2)  — first half Y0, second half Y1.
        """
        self._compute_distances(query)
        n_query = query.shape[0]
        n_combos = len(self._k) * len(self._metrics)
        results = np.empty((n_query, n_combos * 2), dtype=np.float32)

        for i in range(n_query):
            Y0_row, Y1_row = [], []
            for metric in self._metrics:
                dist_i = self._distances[metric][i]
                order  = np.argsort(dist_i)
                # Remove self (distance == 0) if query is from training set
                order  = order[dist_i[order] > 0]

                for k in self._k:
                    Y0_row.append(self._Y[(self._T == 0)][
                        np.argsort(dist_i[self._T == 0])[:k]
                    ].mean())
                    Y1_row.append(self._Y[(self._T == 1)][
                        np.argsort(dist_i[self._T == 1])[:k]
                    ].mean())

            results[i, :n_combos] = Y0_row
            results[i, n_combos:] = Y1_row

        if self._verbose:
            print(f"[KNN] Estimated outcomes shape: {results.shape}")

        return results


def _make_feature_labels(k_values: List[int], metrics: List[str]) -> List[str]:
    """
    Return ordered labels matching the column layout produced by
    _KNearestNeighbors.get_estimated_outcomes().

    Column order (per half, Y0 or Y1):
        for each metric → for each k → one column
    e.g. k=[7,11], metrics=["euclidean","cityblock"] →
        ["k=7 euclidean", "k=11 euclidean", "k=7 cityblock", "k=11 cityblock"]
    """
    labels = []
    for metric in metrics:
        for k in k_values:
            labels.append(f"k={k} {metric}")
    return labels


def _select_by_mutual_info(
    knn_Y:    np.ndarray,
    T:        np.ndarray,
    Y:        np.ndarray,
    k_values: List[int],
    metrics:  List[str],
    mi_k:     int = 11,
    top_m:    int = 1,
) -> Tuple[List[int], List[str], List[str]]:
    """
    Mirrors SelectInformationFromNeighbors from kNearestNeighbors.py.

    Selects the top_m most informative (k, distance) combinations for each
    treatment arm based on mutual information (falls back to Pearson
    correlation when ennemi is not installed).

    Parameters
    ----------
    knn_Y    : (n, n_combos * 2)  — first half Y0 features, second half Y1
    T        : (n,)               — treatment indicator
    Y        : (n,)               — observed outcome
    k_values : list of int        — k values tried (same order as in kNN)
    metrics  : list of str        — distance metrics tried (same order as in kNN)
    mi_k     : int                — k parameter for ennemi pairwise_mi
    top_m    : int                — how many features to select per arm

    Returns
    -------
    selected_idx   : flat column indices into knn_Y (ctrl indices first, then trt)
    ctrl_labels    : human-readable label(s) for the selected control feature(s)
    trt_labels     : human-readable label(s) for the selected treatment feature(s)
    """
    n_info = knn_Y.shape[1] // 2
    labels = _make_feature_labels(k_values, metrics)   # length == n_info

    def _score(features: np.ndarray, target: np.ndarray) -> List[float]:
        if _ENNEMI_AVAILABLE:
            df = pd.DataFrame(features)
            df["target"] = target
            return pairwise_mi(df, k=mi_k).iloc[:-1, -1].tolist()
        else:
            return [
                float(np.corrcoef(features[:, j], target)[0, 1])
                for j in range(features.shape[1])
            ]

    ctrl_mask = T == 0
    trt_mask  = T == 1

    scores_ctrl = _score(knn_Y[ctrl_mask, :n_info], Y[ctrl_mask])
    scores_trt  = _score(knn_Y[trt_mask,  n_info:], Y[trt_mask])

    method = "Mutual Information" if _ENNEMI_AVAILABLE else "Pearson Correlation"

    # ── Control group ranking ────────────────────────────────────────────────
    ctrl_df = pd.DataFrame({
        "label":  labels,
        "score":  scores_ctrl,
        "col_idx": list(range(n_info)),
    }).sort_values("score", ascending=False)

    # ── Treatment group ranking ──────────────────────────────────────────────
    trt_df = pd.DataFrame({
        "label":  labels,
        "score":  scores_trt,
        "col_idx": list(range(n_info)),
    }).sort_values("score", ascending=False)

    selected_ctrl_rows = ctrl_df.iloc[:top_m]
    selected_trt_rows  = trt_df.iloc[:top_m]

    ctrl_col_idx = selected_ctrl_rows["col_idx"].tolist()          # within Y0 half
    trt_col_idx  = [i + n_info for i in selected_trt_rows["col_idx"].tolist()]  # shifted into Y1 half

    ctrl_labels = selected_ctrl_rows["label"].tolist()
    trt_labels  = selected_trt_rows["label"].tolist()

    # ── Pretty report ────────────────────────────────────────────────────────
    sep = "-" * 55
    print(sep)
    print(f"[MINT] kNN Feature Selection  ({method})")
    print(sep)
    print(f"  {'Rank':<5}  {'Group':<12}  {'Config':<22}  {'Score':>10}")
    print(f"  {'-'*4}  {'-'*11}  {'-'*21}  {'-'*10}")
    for rank, (_, row) in enumerate(ctrl_df.iterrows(), 1):
        marker = " ◀ selected" if rank <= top_m else ""
        print(f"  {rank:<5}  {'Control':<12}  {row['label']:<22}  {row['score']:>10.6f}{marker}")
    print()
    for rank, (_, row) in enumerate(trt_df.iterrows(), 1):
        marker = " ◀ selected" if rank <= top_m else ""
        print(f"  {rank:<5}  {'Treatment':<12}  {row['label']:<22}  {row['score']:>10.6f}{marker}")
    print(sep)
    for i, (cl, tl) in enumerate(zip(ctrl_labels, trt_labels), 1):
        print(f"  [Selected #{i}]  Control → {cl}   |   Treatment → {tl}")
    print(sep)

    return ctrl_col_idx + trt_col_idx, ctrl_labels, trt_labels


# =============================================================================
# PyTorch network modules
# =============================================================================

class _EpsilonLayer(nn.Module):
    """Trainable scalar broadcast to batch size — mirrors Keras EpsilonLayer."""

    def __init__(self):
        super().__init__()
        self.epsilon = nn.Parameter(torch.randn(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.epsilon.expand(x.size(0), 1)


class _MINTDragonNet(nn.Module):
    """
    PyTorch version of Modified_DragonNet.py.

    Inputs
    ------
    x      : (batch, input_dim)        — covariates
    y0_knn : (batch, n_y0_info)        — estimated Y(0) from k-NN
    y1_knn : (batch, n_y1_info)        — estimated Y(1) from k-NN

    Outputs (concatenated tensor, shape (batch, 4))
    -------
    [y0_pred, y1_pred, t_pred, epsilon]
    """

    def __init__(
        self,
        input_dim:  int,
        reg_l2:     float     = 0.01,
        n_knn_info: int       = 1,               # features per arm from the kNN selector
        rep_layers: List[int] = (200, 200, 200), # widths of shared representation layers
        hyp_layers: List[int] = (100, 100),      # widths of outcome hypothesis layers
    ):
        super().__init__()
        self.n_knn_info = n_knn_info

        # ── Shared representation (adaptive depth/width) ─────────────────────
        rep_dims   = [input_dim] + list(rep_layers)
        rep_blocks = []
        for in_d, out_d in zip(rep_dims[:-1], rep_dims[1:]):
            rep_blocks += [nn.Linear(in_d, out_d), nn.ELU()]
        self.representation = nn.Sequential(*rep_blocks)
        rep_out = rep_layers[-1]   # output width of the representation

        # ── Propensity head ─────────────────────────────────────────────────
        self.propensity_head = nn.Linear(rep_out, 1)

        # ── Outcome heads (Y0 and Y1, adaptive depth/width) ─────────────────
        # First layer input = representation output + kNN arm features
        hyp_in   = rep_out + n_knn_info
        hyp_dims = [hyp_in] + list(hyp_layers)

        def _make_hyp_head():
            blocks = []
            for in_d, out_d in zip(hyp_dims[:-1], hyp_dims[1:]):
                blocks += [nn.Linear(in_d, out_d), nn.ELU()]
            blocks.append(nn.Linear(hyp_dims[-1], 1))   # output layer (no activation)
            return nn.Sequential(*blocks)

        self.y0_head = _make_hyp_head()
        self.y1_head = _make_hyp_head()

        # ── L2 regularisation on hypothesis heads ───────────────────────────
        self.reg_l2 = reg_l2

        # ── Epsilon ──────────────────────────────────────────────────────────
        self.epsilon_layer = _EpsilonLayer()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x:      torch.Tensor,   # (batch, input_dim)
        y0_knn: torch.Tensor,   # (batch, n_knn_info)
        y1_knn: torch.Tensor,   # (batch, n_knn_info)
    ) -> torch.Tensor:
        # Shared representation
        z = self.representation(x)                          # (batch, rep_layers[-1])

        # Propensity score
        t_pred = torch.sigmoid(self.propensity_head(z))     # (batch, 1)

        # Epsilon
        epsilons = self.epsilon_layer(t_pred)               # (batch, 1)

        # Hypothesis heads — concatenate representation with arm-specific kNN info
        info_y0 = torch.cat([z, y0_knn], dim=1)            # (batch, rep_layers[-1] + n_knn)
        info_y1 = torch.cat([z, y1_knn], dim=1)

        y0_pred = self.y0_head(info_y0)                     # (batch, 1)
        y1_pred = self.y1_head(info_y1)                     # (batch, 1)

        # Output: [y0, y1, t, epsilon] — same layout as Keras model
        out = torch.cat([y0_pred, y1_pred, t_pred, epsilons], dim=1)  # (batch, 4)
        return out

    def l2_regularisation(self) -> torch.Tensor:
        """Sum of squared weights for the hypothesis head parameters."""
        loss = torch.tensor(0.0, requires_grad=True)
        for head in (self.y0_head, self.y1_head):
            for p in head.parameters():
                loss = loss + (p ** 2).sum()
        return self.reg_l2 * loss


# =============================================================================
# Loss functions (mirrors Loss.py)
# =============================================================================

def _regression_loss(y_true: torch.Tensor, t_true: torch.Tensor,
                     y0_pred: torch.Tensor, y1_pred: torch.Tensor) -> torch.Tensor:
    loss0 = ((1.0 - t_true) * (y_true - y0_pred.squeeze(1)) ** 2).sum()
    loss1 = (t_true          * (y_true - y1_pred.squeeze(1)) ** 2).sum()
    return loss0 + loss1


def _bce_propensity(t_true: torch.Tensor, t_pred: torch.Tensor) -> torch.Tensor:
    t_pred_clipped = (t_pred.squeeze(1) + 0.001) / 1.002
    return nn.functional.binary_cross_entropy(t_pred_clipped, t_true, reduction="sum")


def _dragonnet_loss(
    concat_true: torch.Tensor,   # (batch, 2)  [y_true, t_true]
    concat_pred: torch.Tensor,   # (batch, 4)  [y0, y1, t, eps]
) -> torch.Tensor:
    y_true  = concat_true[:, 0]
    t_true  = concat_true[:, 1]
    y0_pred = concat_pred[:, 0:1]
    y1_pred = concat_pred[:, 1:2]
    t_pred  = concat_pred[:, 2:3]
    return _regression_loss(y_true, t_true, y0_pred, y1_pred) + _bce_propensity(t_true, t_pred)


def _tarreg_loss(
    concat_true: torch.Tensor,
    concat_pred: torch.Tensor,
    ratio:       float = 1.0,
) -> torch.Tensor:
    """Targeted regularisation loss — mirrors make_tarreg_loss in Loss.py."""
    vanilla = _dragonnet_loss(concat_true, concat_pred)

    y_true   = concat_true[:, 0]
    t_true   = concat_true[:, 1]
    y0_pred  = concat_pred[:, 0]
    y1_pred  = concat_pred[:, 1]
    t_pred   = concat_pred[:, 2]
    epsilons = concat_pred[:, 3]

    t_pred_s = torch.clamp((t_pred + 0.01) / 1.02, 0.01, 0.99)
    y_pred   = t_true * y1_pred + (1.0 - t_true) * y0_pred
    h        = t_true / t_pred_s - (1.0 - t_true) / (1.0 - t_pred_s)
    y_pert   = y_pred + epsilons * h
    targeted = ((y_true - y_pert) ** 2).sum()

    return vanilla + ratio * targeted


# =============================================================================
# Dataset helper
# =============================================================================

def _make_loader(
    X:      np.ndarray,
    knn_Y0: np.ndarray,
    knn_Y1: np.ndarray,
    T:      np.ndarray,
    Y:      np.ndarray,
    batch_size: int,
    shuffle:    bool = True,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(knn_Y0.astype(np.float32)),
        torch.from_numpy(knn_Y1.astype(np.float32)),
        torch.from_numpy(
            np.stack([Y.ravel(), T.ravel()], axis=1).astype(np.float32)
        ),  # concat_true (batch, 2)
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# =============================================================================
# Main public class
# =============================================================================

class MINTDragonNet:
    """
    MINT-DragonNet: Modified dragonnet with INformaTive k-NN features.

    Wraps a PyTorch implementation of the Modified DragonNet architecture
    augmented with mutual-information-selected k-NN outcome features.

    Training mirrors the two-phase scheme from the original paper:
      Phase 1 — Adam warm-up
      Phase 2 — SGD fine-tuning with early stopping + ReduceLROnPlateau

    Parameters
    ----------
    hidden_rep        : int   — width of the shared representation layers (default 200)
    hidden_hyp        : int   — width of the outcome hypothesis layers    (default 100)
    reg_l2            : float — L2 regularisation on hypothesis heads     (default 0.01)
    targeted_reg      : bool  — use targeted regularisation loss          (default True)
    ratio             : float — targeted regularisation coefficient       (default 1.0)
    k                 : list  — k-NN neighbourhood sizes                  (default [7,11,15])
    distance_metrics  : list  — distance metrics for k-NN                 (default ["euclidean","cityblock","chebyshev"])
    mi_k              : int   — k for ennemi mutual-info estimation       (default 11)
    top_m             : int   — number of kNN features to select per arm  (default 1)
    scale_X           : bool  — standardise covariates before fitting     (default True)
    validation_split  : float — fraction of data held out for validation  (default 0.2)
    batch_size        : int   — mini-batch size                           (default 64)
    epochs_adam       : int   — Phase-1 Adam epochs                      (default 100)
    epochs_sgd        : int   — Phase-2 SGD max epochs                   (default 300)
    lr_adam           : float — Adam learning rate                        (default 1e-3)
    lr_sgd            : float — SGD learning rate                         (default 1e-5)
    momentum          : float — SGD momentum                              (default 0.9)
    nesterov          : bool  — Nesterov momentum for SGD                 (default True)
    patience_adam     : int   — early-stop patience for Phase 1           (default 2)
    patience_sgd      : int   — early-stop patience for Phase 2           (default 40)
    lr_reduce_factor  : float — ReduceLROnPlateau factor                  (default 0.5)
    lr_reduce_patience: int   — ReduceLROnPlateau patience                (default 5)
    device            : str   — 'cpu', 'cuda', or None (auto)            (default None)
    verbose           : bool  — print per-epoch metrics                   (default True)
    """

    def __init__(
        self,
        rep_layers:         List[int] = (200, 200, 200),
        hyp_layers:         List[int] = (100, 100),
        reg_l2:             float = 0.01,
        targeted_reg:       bool  = True,
        ratio:              float = 1.0,
        k:                  List[int]   = (7, 11, 15),
        distance_metrics:   List[str]   = ("euclidean", "cityblock", "chebyshev"),
        mi_k:               int   = 11,
        top_m:              int   = 1,
        scale_X:            bool  = True,
        validation_split:   float = 0.2,
        batch_size:         int   = 64,
        epochs_adam:        int   = 100,
        epochs_sgd:         int   = 300,
        lr_adam:            float = 1e-3,
        lr_sgd:             float = 1e-5,
        momentum:           float = 0.9,
        nesterov:           bool  = True,
        patience_adam:      int   = 2,
        patience_sgd:       int   = 40,
        lr_reduce_factor:   float = 0.5,
        lr_reduce_patience: int   = 5,
        device:             Optional[str] = None,
        verbose:            bool  = True,
    ):
        self.rep_layers              = list(rep_layers)
        self.hyp_layers              = list(hyp_layers)
        self.reg_l2              = reg_l2
        self.targeted_reg        = targeted_reg
        self.ratio               = ratio
        self.k                   = list(k)
        self.distance_metrics    = list(distance_metrics)
        self.mi_k                = mi_k
        self.top_m               = top_m
        self.scale_X             = scale_X
        self.validation_split    = validation_split
        self.batch_size          = batch_size
        self.epochs_adam         = epochs_adam
        self.epochs_sgd          = epochs_sgd
        self.lr_adam             = lr_adam
        self.lr_sgd              = lr_sgd
        self.momentum            = momentum
        self.nesterov            = nesterov
        self.patience_adam       = patience_adam
        self.patience_sgd        = patience_sgd
        self.lr_reduce_factor    = lr_reduce_factor
        self.lr_reduce_patience  = lr_reduce_patience
        self.verbose             = verbose

        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Set after fit()
        self.net_:     Optional[_MINTDragonNet] = None
        self.scaler_:  Optional[StandardScaler] = None
        self._knn:     Optional[_KNearestNeighbors] = None
        self._sel_idx: Optional[List[int]] = None
        self._n_knn_info: int = 1

        # Human-readable selection results (populated during fit)
        self.selected_ctrl_: List[str] = []   # e.g. ["k=7 euclidean"]
        self.selected_trt_:  List[str] = []   # e.g. ["k=11 cityblock"]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _loss_fn(
        self,
        concat_true: torch.Tensor,
        concat_pred: torch.Tensor,
    ) -> torch.Tensor:
        base = (
            _tarreg_loss(concat_true, concat_pred, self.ratio)
            if self.targeted_reg
            else _dragonnet_loss(concat_true, concat_pred)
        )
        return base + self.net_.l2_regularisation()

    def _train_epoch(
        self,
        loader:    DataLoader,
        optimizer: torch.optim.Optimizer,
        phase:     str,
        epoch:     int,
        n_epochs:  int,
    ) -> float:
        self.net_.train()
        total, n = 0.0, 0
        w = len(str(n_epochs))

        with tqdm(
            loader,
            desc=f"  [{phase}] {epoch:>{w}}/{n_epochs}",
            unit="batch",
            bar_format="{l_bar}{bar:35}{r_bar}",
            leave=False,
            disable=not self.verbose,
        ) as pbar:
            for X_b, y0k_b, y1k_b, yt_b in pbar:
                X_b   = X_b.to(self.device)
                y0k_b = y0k_b.to(self.device)
                y1k_b = y1k_b.to(self.device)
                yt_b  = yt_b.to(self.device)

                optimizer.zero_grad()
                pred = self.net_(X_b, y0k_b, y1k_b)
                loss = self._loss_fn(yt_b, pred)
                loss.backward()
                optimizer.step()

                bs = X_b.size(0)
                total += loss.item() * bs
                n     += bs
                pbar.set_postfix(loss=f"{loss.item():.5f}")

        return total / n

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> float:
        self.net_.eval()
        total, n = 0.0, 0
        for X_b, y0k_b, y1k_b, yt_b in loader:
            X_b   = X_b.to(self.device)
            y0k_b = y0k_b.to(self.device)
            y1k_b = y1k_b.to(self.device)
            yt_b  = yt_b.to(self.device)
            pred  = self.net_(X_b, y0k_b, y1k_b)
            loss  = self._loss_fn(yt_b, pred)
            bs    = X_b.size(0)
            total += loss.item() * bs
            n     += bs
        return total / n

    # ------------------------------------------------------------------
    # kNN feature extraction
    # ------------------------------------------------------------------

    def _build_knn_features(
        self,
        trainX: np.ndarray,
        trainT: np.ndarray,
        trainY: np.ndarray,
        testX:  Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Fit kNN on training data, select features via MI, return (Y0, Y1) arrays.
        Also stores human-readable selection results in self.selected_ctrl_ / selected_trt_.
        """
        knn = _KNearestNeighbors(k=self.k, metrics=self.distance_metrics, verbose=self.verbose)
        knn.fit(trainX, trainT, trainY)
        self._knn = knn

        print("[INFO] Computing kNN outcome features for training set...")
        train_knn_Y = knn.get_estimated_outcomes(trainX)      # (n_train, n_combos * 2)

        print("[INFO] Selecting informative kNN features via mutual information...")
        self._sel_idx, ctrl_labels, trt_labels = _select_by_mutual_info(
            train_knn_Y, trainT, trainY,
            k_values = self.k,
            metrics  = self.distance_metrics,
            mi_k     = self.mi_k,
            top_m    = self.top_m,
        )

        # Store human-readable selection for the user
        self.selected_ctrl_: List[str] = ctrl_labels   # e.g. ["k=7 euclidean"]
        self.selected_trt_:  List[str] = trt_labels

        n_info = train_knn_Y.shape[1] // 2
        # _sel_idx: first block are ctrl column indices (within Y0 half),
        #           second block are shifted trt indices (within full array)
        sel_ctrl = [i for i in self._sel_idx if i < n_info]
        sel_trt  = [i - n_info for i in self._sel_idx if i >= n_info]
        if not sel_ctrl: sel_ctrl = [0]
        if not sel_trt:  sel_trt  = [0]

        self._sel_ctrl   = sel_ctrl
        self._sel_trt    = sel_trt
        self._n_knn_info = max(len(sel_ctrl), len(sel_trt))

        train_Y0 = train_knn_Y[:, sel_ctrl]                            # (n_train, top_m)
        train_Y1 = train_knn_Y[:, [i + n_info for i in sel_trt]]

        if testX is not None:
            print("[INFO] Computing kNN outcome features for test set...")
            test_knn_Y = knn.get_estimated_outcomes(testX)
            test_Y0 = test_knn_Y[:, sel_ctrl]
            test_Y1 = test_knn_Y[:, [i + n_info for i in sel_trt]]
            return train_Y0, train_Y1, test_Y0, test_Y1

        return train_Y0, train_Y1, None, None

    def _get_knn_features(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract kNN features for new data using the fitted kNN object."""
        knn_Y  = self._knn.get_estimated_outcomes(X)
        n_info = knn_Y.shape[1] // 2
        Y0 = knn_Y[:, self._sel_ctrl]
        Y1 = knn_Y[:, [i + n_info for i in self._sel_trt]]
        return Y0, Y1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        t: np.ndarray,
        y: np.ndarray,
    ) -> "MINTDragonNet":
        """
        Fit the MINT-DragonNet model.

        Parameters
        ----------
        X : array, shape (n_samples, n_features)   — covariates
        t : array, shape (n_samples,)              — binary treatment indicator (0/1)
        y : array, shape (n_samples,)              — observed outcome
        """
        start   = time.time()
        X       = np.asarray(X, dtype=np.float32)
        T_flat  = np.asarray(t, dtype=np.float32).ravel()
        Y_flat  = np.asarray(y, dtype=np.float32).ravel()
        n, p    = X.shape

        print("=" * 65)
        print("[INFO] MINTDragonNet — fit()")
        print("=" * 65)
        print(f"[INFO] Device             : {self.device}")
        print(f"[INFO] Training samples   : {n}")
        print(f"[INFO] Features           : {p}")
        print(f"[INFO] Control  (T=0)     : {(T_flat==0).sum()}")
        print(f"[INFO] Treated  (T=1)     : {(T_flat==1).sum()}")
        print(f"[INFO] kNN k values       : {self.k}")
        print(f"[INFO] kNN metrics        : {self.distance_metrics}")
        print(f"[INFO] Targeted reg       : {self.targeted_reg}  (ratio={self.ratio})")
        print(f"[INFO] rep_layers         : {self.rep_layers}")
        print(f"[INFO] hyp_layers         : {self.hyp_layers}")
        print(f"[INFO] Batch size         : {self.batch_size}")
        print(f"[INFO] Phase-1 Adam       : {self.epochs_adam} epochs, lr={self.lr_adam}")
        print(f"[INFO] Phase-2 SGD        : {self.epochs_sgd} epochs, lr={self.lr_sgd}")
        print("=" * 65)

        # ── Standardise covariates ────────────────────────────────────────
        if self.scale_X:
            self.scaler_ = StandardScaler()
            X = self.scaler_.fit_transform(X)

        # ── kNN feature extraction ────────────────────────────────────────
        train_Y0, train_Y1, _, _ = self._build_knn_features(X, T_flat, Y_flat)

        # ── Train / validation split ──────────────────────────────────────
        n_val = int(n * self.validation_split)
        idx   = np.random.permutation(n)
        val_i, tr_i = idx[:n_val], idx[n_val:]

        def _split(arr): return arr[val_i], arr[tr_i]

        X_val,  X_tr  = _split(X)
        Y0_val, Y0_tr = _split(train_Y0)
        Y1_val, Y1_tr = _split(train_Y1)
        T_val,  T_tr  = _split(T_flat)
        Y_val,  Y_tr  = _split(Y_flat)

        train_loader = _make_loader(X_tr,  Y0_tr, Y1_tr, T_tr, Y_tr, self.batch_size, shuffle=True)
        val_loader   = _make_loader(X_val, Y0_val, Y1_val, T_val, Y_val, self.batch_size, shuffle=False)

        print(f"[INFO] Training batches   : {len(train_loader)}")
        print(f"[INFO] Validation samples : {n_val}")

        # ── Build network ─────────────────────────────────────────────────
        n_knn = train_Y0.shape[1]   # == top_m (after selection)
        self.net_ = _MINTDragonNet(
            input_dim  = p,
            reg_l2     = self.reg_l2,
            n_knn_info = n_knn,
            rep_layers = self.rep_layers,
            hyp_layers = self.hyp_layers,
        ).to(self.device)

        n_params = sum(p_.numel() for p_ in self.net_.parameters() if p_.requires_grad)
        print(f"[INFO] Network parameters : {n_params:,}")

        # ── Phase 1: Adam ──────────────────────────────────────────────────
        print("-" * 65)
        print(f"[PHASE 1] Adam — {self.epochs_adam} epochs, lr={self.lr_adam}")
        print("-" * 65)
        opt_adam = optim.Adam(self.net_.parameters(), lr=self.lr_adam)

        best_val   = float("inf")
        best_state = None
        no_imp     = 0

        phase1_start = time.time()
        for epoch in range(1, self.epochs_adam + 1):
            tr_loss  = self._train_epoch(train_loader, opt_adam, "Adam", epoch, self.epochs_adam)
            val_loss = self._eval_epoch(val_loader)

            improved = val_loss < best_val
            if improved:
                best_val   = val_loss
                best_state = {k_: v.clone() for k_, v in self.net_.state_dict().items()}
                no_imp     = 0
                tag = " ✓"
            else:
                no_imp += 1
                tag = f" (no imp {no_imp}/{self.patience_adam})"

            if self.verbose:
                print(
                    f"  [Adam] Epoch {epoch:>{len(str(self.epochs_adam))}}/{self.epochs_adam}"
                    f" | train={tr_loss:.5f}  val={val_loss:.5f}{tag}"
                )

            if no_imp >= self.patience_adam:
                print(f"[INFO] Phase-1 early stop at epoch {epoch}")
                break

        print(f"[INFO] Phase 1 done in {time.time()-phase1_start:.1f}s")

        # ── Phase 2: SGD ───────────────────────────────────────────────────
        print("-" * 65)
        print(f"[PHASE 2] SGD — max {self.epochs_sgd} epochs, lr={self.lr_sgd}")
        print("-" * 65)
        opt_sgd = optim.SGD(
            self.net_.parameters(),
            lr=self.lr_sgd,
            momentum=self.momentum,
            nesterov=self.nesterov,
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            opt_sgd,
            mode="min",
            factor=self.lr_reduce_factor,
            patience=self.lr_reduce_patience,
        )

        best_val_sgd   = float("inf")
        best_state_sgd = None
        no_imp_sgd     = 0
        phase2_start   = time.time()

        for epoch in range(1, self.epochs_sgd + 1):
            tr_loss  = self._train_epoch(train_loader, opt_sgd, "SGD ", epoch, self.epochs_sgd)
            val_loss = self._eval_epoch(val_loader)
            scheduler.step(val_loss)
            cur_lr = opt_sgd.param_groups[0]["lr"]

            improved = val_loss < best_val_sgd
            if improved:
                best_val_sgd   = val_loss
                best_state_sgd = {k_: v.clone() for k_, v in self.net_.state_dict().items()}
                no_imp_sgd     = 0
                tag = " ✓ best"
            else:
                no_imp_sgd += 1
                tag = f" (no imp {no_imp_sgd}/{self.patience_sgd})"

            if self.verbose:
                w = len(str(self.epochs_sgd))
                print(
                    f"  [SGD]  Epoch {epoch:>{w}}/{self.epochs_sgd}"
                    f" | train={tr_loss:.5f}  val={val_loss:.5f}"
                    f"  lr={cur_lr:.2e}{tag}"
                )

            if no_imp_sgd >= self.patience_sgd:
                print(f"[INFO] Phase-2 early stop at epoch {epoch}")
                break

        print(f"[INFO] Phase 2 done in {time.time()-phase2_start:.1f}s")

        # Restore best weights from phase 2 (fall back to phase 1 if phase 2 never improved)
        best_final = best_state_sgd if best_state_sgd is not None else best_state
        if best_final is not None:
            self.net_.load_state_dict(best_final)
            best_shown = best_val_sgd if best_state_sgd is not None else best_val
            print(f"[INFO] Best weights restored (val={best_shown:.5f})")

        print("=" * 65)
        print(f"[INFO] Training completed in {time.time()-start:.1f}s")
        print("=" * 65)
        return self

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Predict potential outcomes for new samples.

        Parameters
        ----------
        X : array, shape (n_samples, n_features)

        Returns
        -------
        dict with keys:
            'y0_hat'  — Ŷ(0), shape (n_samples,)
            'y1_hat'  — Ŷ(1), shape (n_samples,)
            't_hat'   — propensity score, shape (n_samples,)
            'tau_hat' — individual treatment effect Ŷ(1) − Ŷ(0), shape (n_samples,)
        """
        if self.net_ is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        X = np.asarray(X, dtype=np.float32)
        if self.scale_X and self.scaler_ is not None:
            X = self.scaler_.transform(X)

        print("[INFO] MINTDragonNet — predict()")
        print(f"[INFO] Test samples: {X.shape[0]}")

        knn_Y0, knn_Y1 = self._get_knn_features(X)

        X_t   = torch.from_numpy(X).to(self.device)
        Y0k_t = torch.from_numpy(knn_Y0.astype(np.float32)).to(self.device)
        Y1k_t = torch.from_numpy(knn_Y1.astype(np.float32)).to(self.device)

        self.net_.eval()
        out = self.net_(X_t, Y0k_t, Y1k_t).cpu().numpy()
        # out columns: [y0, y1, t, epsilon]
        y0_hat  = out[:, 0]
        y1_hat  = out[:, 1]
        t_hat   = out[:, 2]

        return {
            "y0_hat":  y0_hat,
            "y1_hat":  y1_hat,
            "t_hat":   t_hat,
        }