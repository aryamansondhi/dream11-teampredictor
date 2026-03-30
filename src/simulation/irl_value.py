"""
Inverse Reinforcement Learning — Value Approximation Network.

Estimates the "scoring resources remaining" for a batting team
at any point in a T20 innings. This is the IRL-inferred value
function W(s) that feeds into the DRL batting order agent as
a shaped reward signal.

Architecture (from compendium Module 3)
----------------------------------------
  First Innings:  [overs_remaining, wickets_fallen, run_rate,
                   pitch_condition, dew_factor]           → 5 inputs
  Second Innings: [overs_remaining, wickets_fallen, run_rate,
                   target, pitch_condition, dew_factor]   → 6 inputs

Both use 2 hidden layers (64→32 neurons, ReLU) → scalar W(s).

Training regime
---------------
  Inputs: historical ball-by-ball delivery logs
  Labels: actual runs scored from this ball onwards
          (i.e., W(s) = runs_remaining from state s to end of innings)
  Loss:   MSE(W(s), actual_runs_remaining)

IRL connection
--------------
Rather than designing the reward function by hand, we *infer* it
from observed expert (batsman) behaviour: the network learns that
W(s) increases when a boundary is hit and decreases when a wicket
falls, without explicit reward engineering.

This W(s) is then used by BattingOrderDRLAgent as:
  r_t = W(s_{t+1}) - W(s_t)   (advantage-like shaped reward)

Usage
-----
  model = IRLValueNetwork(innings=1)
  model.train(delivery_sequences)
  value = model.predict(state)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# Network hyperparameters
HIDDEN_DIM_1 = 64
HIDDEN_DIM_2 = 32
LEARNING_RATE = 1e-3
N_EPOCHS = 50
BATCH_SIZE = 256


@dataclass
class InningsValueState:
    """State vector for IRL value estimation."""
    overs_remaining: float       # normalised 0-1 (divide by 20)
    wickets_fallen: int          # 0-10
    run_rate: float              # current CRR
    pitch_condition: float       # 0-1 (1=batting friendly)
    dew_factor: float            # 0-1 (1=heavy dew, batting advantage)
    # Second innings only
    target: Optional[float] = None      # normalised (divide by 300)

    def to_vector(self) -> np.ndarray:
        base = [
            self.overs_remaining / 20.0,
            self.wickets_fallen / 10.0,
            min(self.run_rate, 20.0) / 20.0,
            float(self.pitch_condition),
            float(self.dew_factor),
        ]
        if self.target is not None:
            base.append(min(self.target, 300.0) / 300.0)
        return np.array(base, dtype=np.float32)


class IRLValueNetwork:
    """
    Neural network that approximates W(s) = expected runs remaining.

    Uses NumPy for a lightweight implementation that doesn't require
    PyTorch at import time. When PyTorch is available, uses it for
    backpropagation; otherwise uses gradient-free approximation.

    Parameters
    ----------
    innings     : 1 (first innings) or 2 (second innings)
    hidden_dims : tuple of hidden layer sizes (default: (64, 32))
    """

    def __init__(
        self,
        innings: int = 1,
        hidden_dims: tuple[int, int] = (HIDDEN_DIM_1, HIDDEN_DIM_2),
    ) -> None:
        self.innings = innings
        self.input_dim = 5 if innings == 1 else 6
        self.hidden_dims = hidden_dims
        self._weights: Optional[list[np.ndarray]] = None
        self._biases: Optional[list[np.ndarray]] = None
        self._torch_model = None
        self._scaler_mean: Optional[np.ndarray] = None
        self._scaler_std: Optional[np.ndarray] = None
        self._trained = False

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier-initialised weight matrices."""
        dims = [self.input_dim] + list(self.hidden_dims) + [1]
        self._weights = []
        self._biases = []
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            W = np.random.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)
            b = np.zeros(fan_out, dtype=np.float32)
            self._weights.append(W)
            self._biases.append(b)

    def train(
        self,
        delivery_sequences: list[list[dict]],
        n_epochs: int = N_EPOCHS,
        learning_rate: float = LEARNING_RATE,
    ) -> dict:
        """
        Train the value network on historical delivery sequences.

        Each sequence is a list of delivery dicts:
          {"overs_remaining": 12.3, "wickets": 2, "run_rate": 7.2,
           "pitch": 0.6, "dew": 0.2, "runs_remaining": 89, "target": 145}

        Returns training history dict.
        """
        if not delivery_sequences:
            log.warning("No delivery sequences for IRL training.")
            return {}

        # Build dataset
        X, y = self._build_dataset(delivery_sequences)
        if len(X) == 0:
            log.warning("Empty dataset after building from sequences.")
            return {}

        # Normalise inputs
        self._scaler_mean = X.mean(axis=0)
        self._scaler_std = X.std(axis=0) + 1e-8
        X_norm = (X - self._scaler_mean) / self._scaler_std

        # Try PyTorch first
        if self._try_torch_train(X_norm, y, n_epochs, learning_rate):
            self._trained = True
            return {"backend": "pytorch", "n_samples": len(X)}

        # Fall back to NumPy mini-batch SGD
        history = self._numpy_train(X_norm, y, n_epochs, learning_rate)
        self._trained = True
        return {"backend": "numpy", "n_samples": len(X), "final_loss": history[-1]}

    def predict(self, state: InningsValueState) -> float:
        """
        Predict W(s) = expected runs remaining from this state.

        Returns float in [0, 300].
        """
        x = state.to_vector()

        if self._scaler_mean is not None:
            x = (x - self._scaler_mean) / self._scaler_std

        if self._torch_model is not None:
            return self._torch_predict(x)

        return self._numpy_forward(x)

    def predict_batch(self, states: list[InningsValueState]) -> np.ndarray:
        """Batch prediction for efficiency."""
        X = np.array([s.to_vector() for s in states], dtype=np.float32)
        if self._scaler_mean is not None:
            X = (X - self._scaler_mean) / self._scaler_std

        if self._torch_model is not None:
            return self._torch_predict_batch(X)

        return np.array([self._numpy_forward(x) for x in X])

    # ── PyTorch backend ────────────────────────────────────────────────────

    def _try_torch_train(
        self, X: np.ndarray, y: np.ndarray,
        n_epochs: int, lr: float
    ) -> bool:
        try:
            import torch
            import torch.nn as nn

            model = self._build_torch_model()
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            loss_fn = nn.MSELoss()

            X_t = torch.FloatTensor(X)
            y_t = torch.FloatTensor(y).unsqueeze(1)

            model.train()
            for epoch in range(n_epochs):
                perm = torch.randperm(len(X_t))
                for i in range(0, len(X_t), BATCH_SIZE):
                    idx = perm[i:i + BATCH_SIZE]
                    xb, yb = X_t[idx], y_t[idx]
                    opt.zero_grad()
                    loss = loss_fn(model(xb), yb)
                    loss.backward()
                    opt.step()

                if epoch % 10 == 0:
                    with torch.no_grad():
                        total_loss = loss_fn(model(X_t), y_t).item()
                    log.debug("IRL epoch %d/%d loss=%.4f", epoch, n_epochs, total_loss)

            self._torch_model = model
            return True

        except ImportError:
            log.info("PyTorch unavailable. Using NumPy backend for IRL.")
            return False
        except Exception as e:
            log.warning("PyTorch training error: %s. Falling back to NumPy.", e)
            return False

    def _build_torch_model(self):
        import torch.nn as nn
        h1, h2 = self.hidden_dims
        return nn.Sequential(
            nn.Linear(self.input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, 1),
        )

    def _torch_predict(self, x: np.ndarray) -> float:
        import torch
        with torch.no_grad():
            t = torch.FloatTensor(x).unsqueeze(0)
            return float(self._torch_model(t).item())

    def _torch_predict_batch(self, X: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            t = torch.FloatTensor(X)
            return self._torch_model(t).squeeze().numpy()

    # ── NumPy backend ──────────────────────────────────────────────────────

    def _numpy_train(
        self, X: np.ndarray, y: np.ndarray,
        n_epochs: int, lr: float
    ) -> list[float]:
        """Mini-batch SGD with ReLU activations (NumPy)."""
        n = len(X)
        history = []

        for epoch in range(n_epochs):
            perm = np.random.permutation(n)
            epoch_loss = 0.0

            for i in range(0, n, BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]
                xb = X[idx]
                yb = y[idx, None]   # (batch, 1)

                # Forward pass
                activations, pre_acts = self._numpy_forward_cache(xb)
                pred = activations[-1]
                loss = float(np.mean((pred - yb) ** 2))
                epoch_loss += loss * len(xb) / n

                # Backward pass (with gradient clipping for numerical stability)
                delta = 2.0 * (pred - yb) / len(xb)
                np.clip(delta, -5.0, 5.0, out=delta)
                for l in reversed(range(len(self._weights))):
                    dW = activations[l].T @ delta
                    db = delta.sum(axis=0)
                    np.clip(dW, -5.0, 5.0, out=dW)
                    np.clip(db, -5.0, 5.0, out=db)
                    self._weights[l] -= lr * dW
                    self._biases[l] -= lr * db
                    if l > 0:
                        delta = (delta @ self._weights[l].T) * (pre_acts[l] > 0)
                        np.clip(delta, -5.0, 5.0, out=delta)

            history.append(epoch_loss)
            if epoch % 10 == 0:
                log.debug("IRL NumPy epoch %d/%d loss=%.4f", epoch, n_epochs, epoch_loss)

        return history

    def _numpy_forward(self, x: np.ndarray) -> float:
        """Single-sample forward pass."""
        h = x.copy()
        for i, (W, b) in enumerate(zip(self._weights, self._biases)):
            h = h @ W + b
            if i < len(self._weights) - 1:
                h = np.maximum(0, h)  # ReLU
        return float(max(0.0, h.item() if h.size == 1 else h[0]))

    def _numpy_forward_cache(
        self, X: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Batch forward pass caching activations for backprop."""
        activations = [X]
        pre_acts = [X]
        h = X
        for i, (W, b) in enumerate(zip(self._weights, self._biases)):
            z = h @ W + b
            pre_acts.append(z)
            h = np.maximum(0, z) if i < len(self._weights) - 1 else z
            activations.append(h)
        return activations, pre_acts

    # ── Dataset construction ───────────────────────────────────────────────

    def _build_dataset(
        self, sequences: list[list[dict]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert delivery sequences to (X, y) arrays."""
        xs, ys = [], []
        for seq in sequences:
            total_runs = sum(d.get("runs", 0) for d in seq)
            cumulative = 0
            for d in seq:
                overs_rem = float(d.get("overs_remaining", 10))
                wkts = int(d.get("wickets", 0))
                rr = float(d.get("run_rate", 7.0))
                pitch = float(d.get("pitch", 0.5))
                dew = float(d.get("dew", 0.0))
                runs_rem = float(total_runs - cumulative)

                if self.innings == 2:
                    target = float(d.get("target", 160))
                    x = [overs_rem, wkts, rr, pitch, dew, target]
                else:
                    x = [overs_rem, wkts, rr, pitch, dew]

                xs.append(x)
                ys.append(runs_rem)
                cumulative += d.get("runs", 0)

        if not xs:
            return np.zeros((0, self.input_dim)), np.zeros(0)

        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    # ── Persistence ────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save weights to numpy .npz file."""
        arrays = {}
        for i, (W, b) in enumerate(zip(self._weights, self._biases)):
            arrays[f"W{i}"] = W
            arrays[f"b{i}"] = b
        if self._scaler_mean is not None:
            arrays["scaler_mean"] = self._scaler_mean
            arrays["scaler_std"] = self._scaler_std
        np.savez(path, **arrays)
        log.info("IRL value network saved to %s", path)

    def load(self, path: str) -> None:
        """Load weights from numpy .npz file."""
        data = np.load(path)
        n_layers = len(self._weights)
        for i in range(n_layers):
            self._weights[i] = data[f"W{i}"]
            self._biases[i] = data[f"b{i}"]
        if "scaler_mean" in data:
            self._scaler_mean = data["scaler_mean"]
            self._scaler_std = data["scaler_std"]
        self._trained = True
        log.info("IRL value network loaded from %s", path)


def build_irl_value_function(
    delivery_sequences: list[list[dict]],
    innings: int = 1,
) -> IRLValueNetwork:
    """
    Convenience factory: build and train an IRL value network.

    Returns a trained IRLValueNetwork callable as irl_fn(obs_vector).
    """
    net = IRLValueNetwork(innings=innings)
    result = net.train(delivery_sequences)
    log.info("IRL value network trained: %s", result)
    return net
