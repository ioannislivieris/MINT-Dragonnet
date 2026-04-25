"""
kNN-DragonNet — PyTorch implementation
========================================
Same architecture as MINT-DragonNet but uses a **fixed** k and distance metric
for both treatment and control arms — no mutual-information selection step.

Usage
-----
    from models.knn_dragonnet import KNNDragonNet

    model = KNNDragonNet(
        k        = 11,
        metric   = "euclidean",
        ...
    )
    model.fit(X=trainX, t=trainT, y=trainY)
    predictions = model.predict(X=testX)
    # predictions['y0_hat'], predictions['y1_hat'],
    # predictions['tau_hat'], predictions['t_hat']

Differences from MINTDragonNet
--------------------------------
- Single fixed k (int) instead of a list to search over
- Single fixed distance metric (str) instead of a list
- No MI-based feature selection — the single (k, metric) kNN column is used
  directly for both arms
- No ennemi dependency
"""

import time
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


# =============================================================================
# K-Nearest Neighbors outcome estimator (fixed k and metric)
# =============================================================================

class _FixedKNN:
    """
    Estimates counterfactual outcomes for each arm using a single
    fixed k and a single distance metric.

    Parameters
    ----------
    k      : int — neighbourhood size
    metric : str — scipy cdist-compatible distance metric
    """

    def __init__(self, k: int = 11, metric: str = "euclidean"):
        self.k      = k
        self.metric = metric

    def fit(self, X: np.ndarray, T: np.ndarray, Y: np.ndarray) -> "_FixedKNN":
        self._X = X
        self._T = T.ravel()
        self._Y = Y.ravel()
        return self

    def get_estimated_outcomes(self, query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        query : (n_query, n_features)

        Returns
        -------
        Y0_hat : (n_query, 1)  — mean outcome of k nearest control neighbours
        Y1_hat : (n_query, 1)  — mean outcome of k nearest treated neighbours
        """
        dist_matrix = cdist(query, self._X, self.metric)   # (n_query, n_train)
        n_query = query.shape[0]

        Y0_hat = np.empty(n_query, dtype=np.float32)
        Y1_hat = np.empty(n_query, dtype=np.float32)

        ctrl_mask = self._T == 0
        trt_mask  = self._T == 1

        for i in range(n_query):
            dist_i = dist_matrix[i]

            # Distances to control pool — exclude self (dist == 0)
            d_ctrl   = dist_i[ctrl_mask]
            y_ctrl   = self._Y[ctrl_mask]
            order_c  = np.argsort(d_ctrl)
            order_c  = order_c[d_ctrl[order_c] > 0] if (d_ctrl == 0).any() else order_c
            Y0_hat[i] = y_ctrl[order_c[: self.k]].mean()

            # Distances to treatment pool — exclude self
            d_trt    = dist_i[trt_mask]
            y_trt    = self._Y[trt_mask]
            order_t  = np.argsort(d_trt)
            order_t  = order_t[d_trt[order_t] > 0] if (d_trt == 0).any() else order_t
            Y1_hat[i] = y_trt[order_t[: self.k]].mean()

        return Y0_hat.reshape(-1, 1), Y1_hat.reshape(-1, 1)


# =============================================================================
# Shared PyTorch modules (identical to MINTDragonNet internals)
# =============================================================================

class _EpsilonLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.epsilon = nn.Parameter(torch.randn(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.epsilon.expand(x.size(0), 1)


class _DragonNetModule(nn.Module):
    """
    Three-head DragonNet with kNN-augmented outcome heads.

    Inputs : x (batch, input_dim), y0_knn (batch, 1), y1_knn (batch, 1)
    Output : (batch, 4)  →  [y0_pred, y1_pred, t_pred, epsilon]
    """

    def __init__(
        self,
        input_dim:  int,
        reg_l2:     float     = 0.01,
        rep_layers: List[int] = (200, 200, 200),
        hyp_layers: List[int] = (100, 100),
    ):
        super().__init__()

        # ── Shared representation ────────────────────────────────────────────
        rep_dims = [input_dim] + list(rep_layers)
        rep_blocks: List[nn.Module] = []
        for in_d, out_d in zip(rep_dims[:-1], rep_dims[1:]):
            rep_blocks += [nn.Linear(in_d, out_d), nn.ELU()]
        self.representation = nn.Sequential(*rep_blocks)
        rep_out = rep_layers[-1]

        # ── Propensity head ──────────────────────────────────────────────────
        self.propensity_head = nn.Linear(rep_out, 1)

        # ── Outcome heads  (rep + 1 kNN scalar per arm) ──────────────────────
        hyp_in   = rep_out + 1          # +1 for the single kNN scalar
        hyp_dims = [hyp_in] + list(hyp_layers)

        def _head() -> nn.Sequential:
            blocks: List[nn.Module] = []
            for in_d, out_d in zip(hyp_dims[:-1], hyp_dims[1:]):
                blocks += [nn.Linear(in_d, out_d), nn.ELU()]
            blocks.append(nn.Linear(hyp_dims[-1], 1))
            return nn.Sequential(*blocks)

        self.y0_head = _head()
        self.y1_head = _head()

        self.reg_l2       = reg_l2
        self.epsilon_layer = _EpsilonLayer()
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x:      torch.Tensor,   # (batch, input_dim)
        y0_knn: torch.Tensor,   # (batch, 1)
        y1_knn: torch.Tensor,   # (batch, 1)
    ) -> torch.Tensor:
        z        = self.representation(x)
        t_pred   = torch.sigmoid(self.propensity_head(z))
        epsilons = self.epsilon_layer(t_pred)
        y0_pred  = self.y0_head(torch.cat([z, y0_knn], dim=1))
        y1_pred  = self.y1_head(torch.cat([z, y1_knn], dim=1))
        return torch.cat([y0_pred, y1_pred, t_pred, epsilons], dim=1)

    def l2_regularisation(self) -> torch.Tensor:
        loss = torch.tensor(0.0, requires_grad=True)
        for head in (self.y0_head, self.y1_head):
            for p in head.parameters():
                loss = loss + (p ** 2).sum()
        return self.reg_l2 * loss


# =============================================================================
# Loss functions (identical to MINTDragonNet)
# =============================================================================

def _regression_loss(y_true, t_true, y0_pred, y1_pred):
    loss0 = ((1.0 - t_true) * (y_true - y0_pred.squeeze(1)) ** 2).sum()
    loss1 = (t_true          * (y_true - y1_pred.squeeze(1)) ** 2).sum()
    return loss0 + loss1


def _bce_propensity(t_true, t_pred):
    t_clipped = (t_pred.squeeze(1) + 0.001) / 1.002
    return nn.functional.binary_cross_entropy(t_clipped, t_true, reduction="sum")


def _dragonnet_loss(concat_true, concat_pred):
    y_true  = concat_true[:, 0]
    t_true  = concat_true[:, 1]
    return (
        _regression_loss(y_true, t_true, concat_pred[:, 0:1], concat_pred[:, 1:2])
        + _bce_propensity(t_true, concat_pred[:, 2:3])
    )


def _tarreg_loss(concat_true, concat_pred, ratio=1.0):
    vanilla  = _dragonnet_loss(concat_true, concat_pred)
    y_true   = concat_true[:, 0]
    t_true   = concat_true[:, 1]
    y0_pred  = concat_pred[:, 0]
    y1_pred  = concat_pred[:, 1]
    t_pred   = torch.clamp((concat_pred[:, 2] + 0.01) / 1.02, 0.01, 0.99)
    epsilons = concat_pred[:, 3]
    y_pred   = t_true * y1_pred + (1.0 - t_true) * y0_pred
    h        = t_true / t_pred - (1.0 - t_true) / (1.0 - t_pred)
    targeted = ((y_true - (y_pred + epsilons * h)) ** 2).sum()
    return vanilla + ratio * targeted


# =============================================================================
# DataLoader helper
# =============================================================================

def _make_loader(
    X:       np.ndarray,
    knn_Y0:  np.ndarray,
    knn_Y1:  np.ndarray,
    T:       np.ndarray,
    Y:       np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(knn_Y0.astype(np.float32)),
        torch.from_numpy(knn_Y1.astype(np.float32)),
        torch.from_numpy(
            np.stack([Y.ravel(), T.ravel()], axis=1).astype(np.float32)
        ),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# =============================================================================
# Main public class
# =============================================================================

class KNNDragonNet:
    """
    kNN-DragonNet: DragonNet with k-nearest-neighbour outcome features.

    Identical to MINTDragonNet but uses a **single fixed** (k, metric) pair
    for both treatment and control arms — no mutual-information search.

    Parameters
    ----------
    k                 : int   — k-NN neighbourhood size                   (default 11)
    metric            : str   — distance metric (scipy cdist compatible)  (default "euclidean")
    rep_layers        : tuple — shared representation layer widths        (default (200,200,200))
    hyp_layers        : tuple — outcome head layer widths                 (default (100,100))
    reg_l2            : float — L2 regularisation on hypothesis heads     (default 0.01)
    targeted_reg      : bool  — use targeted regularisation loss          (default True)
    ratio             : float — targeted regularisation coefficient       (default 1.0)
    scale_X           : bool  — standardise covariates before fitting     (default True)
    validation_split  : float — fraction held out for validation          (default 0.2)
    batch_size        : int   — mini-batch size                           (default 64)
    epochs_adam       : int   — Phase-1 Adam epochs                      (default 100)
    epochs_sgd        : int   — Phase-2 SGD max epochs                   (default 300)
    lr_adam           : float — Adam learning rate                        (default 1e-3)
    lr_sgd            : float — SGD learning rate                         (default 1e-5)
    momentum          : float — SGD momentum                              (default 0.9)
    nesterov          : bool  — Nesterov momentum for SGD                 (default True)
    patience_adam     : int   — early-stop patience for Phase 1           (default 2)
    patience_sgd      : int   — early-stop patience for Phase 2           (default 40)
    lr_reduce_factor  : float — ReduceLROnPlateau reduction factor        (default 0.5)
    lr_reduce_patience: int   — ReduceLROnPlateau patience                (default 5)
    device            : str   — 'cpu', 'cuda', or None (auto-detect)     (default None)
    verbose           : bool  — print per-epoch metrics                   (default True)
    """

    def __init__(
        self,
        k:                  int   = 11,
        metric:             str   = "euclidean",
        rep_layers:         Tuple = (200, 200, 200),
        hyp_layers:         Tuple = (100, 100),
        reg_l2:             float = 0.01,
        targeted_reg:       bool  = True,
        ratio:              float = 1.0,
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
        self.k                   = k
        self.metric              = metric
        self.rep_layers          = list(rep_layers)
        self.hyp_layers          = list(hyp_layers)
        self.reg_l2              = reg_l2
        self.targeted_reg        = targeted_reg
        self.ratio               = ratio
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

        # Populated after fit()
        self.net_:    Optional[_DragonNetModule] = None
        self.scaler_: Optional[StandardScaler]   = None
        self._knn:    Optional[_FixedKNN]        = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _loss_fn(self, concat_true: torch.Tensor, concat_pred: torch.Tensor) -> torch.Tensor:
        base = (
            _tarreg_loss(concat_true, concat_pred, self.ratio)
            if self.targeted_reg
            else _dragonnet_loss(concat_true, concat_pred)
        )
        return base + self.net_.l2_regularisation()

    def _train_epoch(self, loader, optimizer, phase, epoch, n_epochs) -> float:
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

                bs    = X_b.size(0)
                total += loss.item() * bs
                n     += bs
                pbar.set_postfix(loss=f"{loss.item():.5f}")

        return total / n

    @torch.no_grad()
    def _eval_epoch(self, loader) -> float:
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
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        t: np.ndarray,
        y: np.ndarray,
    ) -> "KNNDragonNet":
        """
        Fit the kNN-DragonNet model.

        Parameters
        ----------
        X : (n_samples, n_features) — covariates
        t : (n_samples,)            — binary treatment indicator (0/1)
        y : (n_samples,)            — observed outcome
        """
        start  = time.time()
        X      = np.asarray(X, dtype=np.float32)
        T_flat = np.asarray(t, dtype=np.float32).ravel()
        Y_flat = np.asarray(y, dtype=np.float32).ravel()
        n, p   = X.shape

        print("=" * 65)
        print("[INFO] KNNDragonNet — fit()")
        print("=" * 65)
        print(f"[INFO] Device             : {self.device}")
        print(f"[INFO] Training samples   : {n}")
        print(f"[INFO] Features           : {p}")
        print(f"[INFO] Control  (T=0)     : {(T_flat==0).sum()}")
        print(f"[INFO] Treated  (T=1)     : {(T_flat==1).sum()}")
        print(f"[INFO] kNN config         : k={self.k},  metric='{self.metric}'")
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

        # ── kNN feature extraction (no selection needed) ──────────────────
        print(f"[INFO] Computing kNN features  (k={self.k}, metric='{self.metric}')...")
        self._knn = _FixedKNN(k=self.k, metric=self.metric)
        self._knn.fit(X, T_flat, Y_flat)
        train_Y0, train_Y1 = self._knn.get_estimated_outcomes(X)
        print(f"[INFO] kNN features shape : {train_Y0.shape}  (per arm)")

        # ── Train / validation split ──────────────────────────────────────
        n_val = int(n * self.validation_split)
        idx   = np.random.permutation(n)
        val_i, tr_i = idx[:n_val], idx[n_val:]

        def _split(arr):
            return arr[val_i], arr[tr_i]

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
        self.net_ = _DragonNetModule(
            input_dim  = p,
            reg_l2     = self.reg_l2,
            rep_layers = self.rep_layers,
            hyp_layers = self.hyp_layers,
        ).to(self.device)

        n_params = sum(p_.numel() for p_ in self.net_.parameters() if p_.requires_grad)
        print(f"[INFO] Network parameters : {n_params:,}")

        # ── Phase 1: Adam ─────────────────────────────────────────────────
        print("-" * 65)
        print(f"[PHASE 1] Adam — {self.epochs_adam} epochs, lr={self.lr_adam}")
        print("-" * 65)
        opt_adam   = optim.Adam(self.net_.parameters(), lr=self.lr_adam)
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
                w = len(str(self.epochs_adam))
                print(
                    f"  [Adam] Epoch {epoch:>{w}}/{self.epochs_adam}"
                    f" | train={tr_loss:.5f}  val={val_loss:.5f}{tag}"
                )

            if no_imp >= self.patience_adam:
                print(f"[INFO] Phase-1 early stop at epoch {epoch}")
                break

        print(f"[INFO] Phase 1 done in {time.time()-phase1_start:.1f}s")

        # ── Phase 2: SGD ──────────────────────────────────────────────────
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
            opt_sgd, mode="min", factor=self.lr_reduce_factor, patience=self.lr_reduce_patience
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
        X : (n_samples, n_features)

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

        print("[INFO] KNNDragonNet — predict()")
        print(f"[INFO] Test samples : {X.shape[0]}")
        print(f"[INFO] kNN config   : k={self.k},  metric='{self.metric}'")

        knn_Y0, knn_Y1 = self._knn.get_estimated_outcomes(X)

        X_t   = torch.from_numpy(X).to(self.device)
        Y0k_t = torch.from_numpy(knn_Y0).to(self.device)
        Y1k_t = torch.from_numpy(knn_Y1).to(self.device)

        self.net_.eval()
        out = self.net_(X_t, Y0k_t, Y1k_t).cpu().numpy()

        y0_hat  = out[:, 0]
        y1_hat  = out[:, 1]
        t_hat   = out[:, 2]
        
        return {
            "y0_hat":  y0_hat,
            "y1_hat":  y1_hat,
            "t_hat":   t_hat,
        }