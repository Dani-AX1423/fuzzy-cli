#!/usr/bin/env python3
"""Pure-NumPy Hybrid Neural Network: Intent MLP, Token Scorer MLP, and Siamese Encoder."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from tokenizer import DEFAULT_DIM

STORAGE_DIR = Path(os.path.expanduser("~/.local/share/fuzzy-cli"))
WEIGHTS_PATH = STORAGE_DIR / "weights.npz"

INTENT_NAMES = ("NAVIGATE", "FIND_FILE", "FIND_FOLDER", "OPEN_TARGET", "PEEK_TARGET")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class AdamOptimizer:
    """Minimal pure-NumPy Adam optimizer for a dict of parameter arrays."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1_corr = 1.0 - self.beta1**self.t
        b2_corr = 1.0 - self.beta2**self.t
        for k, g in grads.items():
            m = self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            v = self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = m / b1_corr
            v_hat = v / b2_corr
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class HybridNavNet:
    """Dual-head MLP + Siamese projection encoder implemented purely in NumPy.

    Heads:
    - Intent Classifier: (dim) -> 64 (ReLU) -> 5 (Softmax)
    - Token Scorer:      (2*dim) -> 32 (ReLU) -> 1 (Sigmoid)
    - Siamese Encoder:   (dim) -> 64 (Tanh) -> L2-normalize
    """

    def __init__(
        self,
        dim: int = DEFAULT_DIM,
        intent_hidden: int = 64,
        num_intents: int = 5,
        token_hidden: int = 32,
        siam_dim: int = 64,
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.intent_hidden = intent_hidden
        self.num_intents = num_intents
        self.token_hidden = token_hidden
        self.siam_dim = siam_dim

        rng = np.random.default_rng(seed)

        # He init for ReLU layers, Xavier init for Tanh layer
        self.params: dict[str, np.ndarray] = {
            # Intent classifier MLP
            "W1": (rng.standard_normal((dim, intent_hidden)) * np.sqrt(2.0 / dim)).astype(np.float32),
            "b1": np.zeros(intent_hidden, dtype=np.float32),
            "W2": (rng.standard_normal((intent_hidden, num_intents)) * np.sqrt(2.0 / intent_hidden)).astype(np.float32),
            "b2": np.zeros(num_intents, dtype=np.float32),
            # Token scorer MLP (takes [word_vec, prompt_context_vec])
            "Wt1": (rng.standard_normal((dim * 2, token_hidden)) * np.sqrt(2.0 / (dim * 2))).astype(np.float32),
            "bt1": np.zeros(token_hidden, dtype=np.float32),
            "Wt2": (rng.standard_normal((token_hidden, 1)) * np.sqrt(2.0 / token_hidden)).astype(np.float32),
            "bt2": np.zeros(1, dtype=np.float32),
            # Siamese projection encoder
            "Ws": (rng.standard_normal((dim, siam_dim)) * np.sqrt(1.0 / dim)).astype(np.float32),
            "bs": np.zeros(siam_dim, dtype=np.float32),
        }

    # --- Intent Classifier ---

    def forward_intent(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        z1 = x @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)
        logits = a1 @ self.params["W2"] + self.params["b2"]
        probs = _softmax(logits)
        return probs, (x, z1, a1)

    def intent_loss_and_grads(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray]]:
        probs, (x_in, z1, a1) = self.forward_intent(x)
        bsz = x_in.shape[0]
        eps = 1e-8
        loss = float(-np.mean(np.log(probs[np.arange(bsz), y] + eps)))

        dlogits = probs.copy()
        dlogits[np.arange(bsz), y] -= 1.0
        dlogits /= bsz

        dW2 = a1.T @ dlogits
        db2 = dlogits.sum(axis=0)
        da1 = dlogits @ self.params["W2"].T
        dz1 = da1 * (z1 > 0.0)
        dW1 = x_in.T @ dz1
        db1 = dz1.sum(axis=0)

        return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def predict_intent(self, x: np.ndarray) -> np.ndarray:
        """Return class probabilities of shape ``(N, num_intents)`` or ``(num_intents,)``."""
        single = x.ndim == 1
        arr = x[None, :] if single else x
        probs, _ = self.forward_intent(arr)
        return probs[0] if single else probs

    # --- Token Scorer MLP ---

    def forward_tokens(
        self, word_vecs: np.ndarray, prompt_vecs: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        xt = np.concatenate([word_vecs, prompt_vecs], axis=1)
        z1 = xt @ self.params["Wt1"] + self.params["bt1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.params["Wt2"] + self.params["bt2"]
        probs = _sigmoid(z2)
        return probs, (xt, z1, a1)

    def token_loss_and_grads(
        self, word_vecs: np.ndarray, prompt_vecs: np.ndarray, y: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray]]:
        probs, (xt, z1, a1) = self.forward_tokens(word_vecs, prompt_vecs)
        bsz = xt.shape[0]
        yt = y.reshape(-1, 1)
        eps = 1e-7
        loss = float(-np.mean(yt * np.log(probs + eps) + (1.0 - yt) * np.log(1.0 - probs + eps)))

        dz2 = (probs - yt) / bsz
        dWt2 = a1.T @ dz2
        dbt2 = dz2.sum(axis=0)
        da1 = dz2 @ self.params["Wt2"].T
        dz1 = da1 * (z1 > 0.0)
        dWt1 = xt.T @ dz1
        dbt1 = dz1.sum(axis=0)

        return loss, {"Wt1": dWt1, "bt1": dbt1, "Wt2": dWt2, "bt2": dbt2}

    def score_tokens(self, word_vecs: np.ndarray, prompt_vec: np.ndarray) -> np.ndarray:
        """Score each word vector in ``(M, dim)`` against a single ``prompt_vec (dim,)``."""
        if word_vecs.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        p_ctx = np.broadcast_to(prompt_vec, word_vecs.shape)
        probs, _ = self.forward_tokens(word_vecs, p_ctx)
        return probs.reshape(-1)

    # --- Siamese Projection Encoder ---

    def _forward_siam(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = x @ self.params["Ws"] + self.params["bs"]
        h = np.tanh(z)
        norm = np.linalg.norm(h, axis=1, keepdims=True)
        norm = np.maximum(norm, 1e-8)
        e = h / norm
        return e, h, norm

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Project input vector(s) into L2-normalized 64-D Siamese embedding space."""
        single = x.ndim == 1
        arr = x[None, :] if single else x
        e, _, _ = self._forward_siam(arr)
        return e[0] if single else e

    def siamese_triplet_loss_and_grads(
        self,
        anchor: np.ndarray,
        positive: np.ndarray,
        negative: np.ndarray,
        margin: float = 0.25,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Cosine Triplet Margin Loss: ``max(0, margin + cos(a, n) - cos(a, p))``."""
        ea, ha, na = self._forward_siam(anchor)
        ep, hp, np_ = self._forward_siam(positive)
        en, hn, nn = self._forward_siam(negative)

        sim_pos = np.sum(ea * ep, axis=1)
        sim_neg = np.sum(ea * en, axis=1)
        raw = margin + sim_neg - sim_pos
        active = (raw > 0.0).astype(np.float32)
        loss = float(np.mean(np.maximum(0.0, raw)))

        bsz = anchor.shape[0]
        coeff = (active / bsz)[:, None]

        d_ea = coeff * (en - ep)
        d_ep = coeff * (-ea)
        d_en = coeff * ea

        def back_branch(d_e: np.ndarray, e: np.ndarray, h: np.ndarray, norm: np.ndarray) -> np.ndarray:
            dot = np.sum(d_e * e, axis=1, keepdims=True)
            d_h = (d_e - e * dot) / norm
            return d_h * (1.0 - h * h)

        dza = back_branch(d_ea, ea, ha, na)
        dzp = back_branch(d_ep, ep, hp, np_)
        dzn = back_branch(d_en, en, hn, nn)

        dWs = anchor.T @ dza + positive.T @ dzp + negative.T @ dzn
        dbs = dza.sum(axis=0) + dzp.sum(axis=0) + dzn.sum(axis=0)

        return loss, {"Ws": dWs, "bs": dbs}

    # --- Persistence ---

    def save_weights(self, path: Path = WEIGHTS_PATH) -> None:
        path = Path(os.path.expanduser(str(path)))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.params)

    def load_weights(self, path: Path = WEIGHTS_PATH) -> None:
        path = Path(os.path.expanduser(str(path)))
        with np.load(path) as data:
            for k in self.params:
                self.params[k] = data[k].astype(np.float32, copy=True)
