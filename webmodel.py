"""
Portable GRU model for the web app: a Keras model exported to JSON (export_web_model.py) and a
NumPy forward pass that mirrors public/keras-engine.js line for line. No TensorFlow needed.

File format (web_model.json)
  {"format": "fallriskpredict-web-model", "version": 1,
   "class_names": [...], "positive_classes": [...], "window": 15, "features": ["lm0_x", ...],
   "models": [{"name": "S1.keras", "subjects": ["S1"] | null, "scaler": {"mean": T, "std": T} | null,
               "layers": [{"type": "GRU", "config": {...}, "weights": {"kernel": T, ...}}, ...]}]}
  T = {"shape": [...], "dtype": "float32", "b64": "<little-endian float32, base64>"}
  subjects = null marks the default model, used for subjects that are in no LOSO fold.
"""
from __future__ import annotations

import base64
import json

import numpy as np

FORMAT = "fallriskpredict-web-model"
VERSION = 1

# Layers that do nothing at inference time
IDENTITY = {"InputLayer", "Dropout", "SpatialDropout1D", "GaussianNoise", "GaussianDropout",
            "AlphaDropout", "ActivityRegularization"}
RNN = {"GRU", "LSTM", "SimpleRNN"}
SUPPORTED = IDENTITY | RNN | {"Dense", "Activation", "BatchNormalization", "LayerNormalization",
                              "Flatten", "GlobalAveragePooling1D", "GlobalMaxPooling1D", "Conv1D"}
ACTIVATIONS = {"linear", "relu", "relu6", "sigmoid", "hard_sigmoid", "tanh", "softmax", "elu",
               "selu", "gelu", "swish", "silu", "softplus", "softsign", "leaky_relu", "mish"}


# ----------------------------------------------------------------------------
# tensors <-> JSON
# ----------------------------------------------------------------------------
def pack(a) -> dict:
    a = np.ascontiguousarray(np.asarray(a, dtype="<f4"))
    return {"shape": list(a.shape), "dtype": "float32", "b64": base64.b64encode(a.tobytes()).decode()}


def unpack(t: dict) -> np.ndarray:
    a = np.frombuffer(base64.b64decode(t["b64"]), dtype="<f4")
    return a.reshape(t["shape"]).astype(np.float32)


def load(path) -> dict:
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    if spec.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    return spec


# ----------------------------------------------------------------------------
# forward pass (keep identical to public/keras-engine.js)
# ----------------------------------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def activation(name: str, x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    if name in (None, "linear"):
        return x
    if name == "relu":
        return np.maximum(x, 0)
    if name == "relu6":
        return np.clip(x, 0, 6)
    if name == "sigmoid":
        return _sigmoid(x)
    if name == "hard_sigmoid":          # Keras 3: relu6(x + 3) / 6
        return np.clip(x / 6.0 + 0.5, 0, 1)
    if name == "tanh":
        return np.tanh(x)
    if name == "softmax":
        e = np.exp(x - x.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)
    if name == "elu":
        return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    if name == "selu":
        return 1.0507009873554805 * np.where(x > 0, x, 1.6732632423543772 * np.expm1(np.minimum(x, 0)))
    if name == "gelu":                  # Keras default approximate=False
        from math import erf, sqrt
        return 0.5 * x * (1 + np.vectorize(erf)(x / sqrt(2)))
    if name in ("swish", "silu"):
        return x * _sigmoid(x)
    if name == "softplus":
        return np.logaddexp(0, x)
    if name == "softsign":
        return x / (1 + np.abs(x))
    if name == "leaky_relu":
        return np.where(x > 0, x, alpha * x)
    if name == "mish":
        return x * np.tanh(np.logaddexp(0, x))
    raise ValueError(f"activation '{name}' is not supported")


def _rnn(layer, x):
    """x: (batch, T, f) -> (batch, T, u) or (batch, u)"""
    cfg, w = layer["config"], layer["W"]
    typ, u = layer["type"], cfg["units"]
    act, ract = cfg.get("activation", "tanh"), cfg.get("recurrent_activation", "sigmoid")
    K, R, b = w["kernel"], w["recurrent_kernel"], w.get("bias")
    n, T, _ = x.shape
    steps = range(T - 1, -1, -1) if cfg.get("go_backwards") else range(T)
    h = np.zeros((n, u), np.float32)
    c = np.zeros((n, u), np.float32)
    outs = []
    for t in steps:
        xt = x[:, t, :]
        if typ == "GRU":
            if cfg.get("reset_after", True):
                bi, br = (b[0], b[1]) if b is not None else (0.0, 0.0)
                xp, hp = xt @ K + bi, h @ R + br
                z = activation(ract, xp[:, :u] + hp[:, :u])
                r = activation(ract, xp[:, u:2 * u] + hp[:, u:2 * u])
                hh = activation(act, xp[:, 2 * u:] + r * hp[:, 2 * u:])
            else:
                bi = b if b is not None else np.zeros(3 * u, np.float32)
                xp = xt @ K + bi
                z = activation(ract, xp[:, :u] + h @ R[:, :u])
                r = activation(ract, xp[:, u:2 * u] + h @ R[:, u:2 * u])
                hh = activation(act, xp[:, 2 * u:] + (r * h) @ R[:, 2 * u:])
            h = z * h + (1 - z) * hh
        elif typ == "LSTM":
            g = xt @ K + h @ R + (b if b is not None else 0.0)
            i = activation(ract, g[:, :u])
            f = activation(ract, g[:, u:2 * u])
            cc = activation(act, g[:, 2 * u:3 * u])
            o = activation(ract, g[:, 3 * u:])
            c = f * c + i * cc
            h = o * activation(act, c)
        else:  # SimpleRNN
            h = activation(act, xt @ K + h @ R + (b if b is not None else 0.0))
        outs.append(h)
    if cfg.get("return_sequences"):
        return np.stack(outs, 1)       # Keras keeps the processing order for go_backwards
    return h


def _conv1d(layer, x):
    cfg, w = layer["config"], layer["W"]
    K = w["kernel"]                      # (k, f_in, f_out)
    k, s, d = K.shape[0], cfg["strides"], cfg["dilation_rate"]
    if cfg["padding"] == "causal":
        x = np.pad(x, ((0, 0), ((k - 1) * d, 0), (0, 0)))
    elif cfg["padding"] == "same":
        tot = max((int(np.ceil(x.shape[1] / s)) - 1) * s + (k - 1) * d + 1 - x.shape[1], 0)
        x = np.pad(x, ((0, 0), (tot // 2, tot - tot // 2), (0, 0)))
    T_out = (x.shape[1] - (k - 1) * d - 1) // s + 1
    y = np.zeros((x.shape[0], T_out, K.shape[2]), np.float32)
    for t in range(T_out):
        for j in range(k):
            y[:, t, :] += x[:, t * s + j * d, :] @ K[j]
    if "bias" in w:
        y += w["bias"]
    return activation(cfg.get("activation"), y)


def apply_layer(layer, x):
    typ, cfg, w = layer["type"], layer["config"], layer["W"]
    if typ in IDENTITY:
        return x
    if typ in RNN:
        return _rnn(layer, x)
    if typ == "Dense":
        y = x @ w["kernel"]
        if "bias" in w:
            y = y + w["bias"]
        return activation(cfg.get("activation"), y, cfg.get("negative_slope", 0.2))
    if typ == "Activation":
        return activation(cfg["activation"], x)
    if typ == "BatchNormalization":
        g = w.get("gamma", 1.0)
        bt = w.get("beta", 0.0)
        return (x - w["moving_mean"]) / np.sqrt(w["moving_variance"] + cfg["epsilon"]) * g + bt
    if typ == "LayerNormalization":
        m = x.mean(-1, keepdims=True)
        v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / np.sqrt(v + cfg["epsilon"]) * w.get("gamma", 1.0) + w.get("beta", 0.0)
    if typ == "Flatten":
        return x.reshape(x.shape[0], -1)
    if typ == "GlobalAveragePooling1D":
        return x.mean(1)
    if typ == "GlobalMaxPooling1D":
        return x.max(1)
    if typ == "Conv1D":
        return _conv1d(layer, x)
    raise ValueError(f"layer type {typ} is not supported")


def decode_model(m: dict) -> dict:
    """Unpack the base64 tensors of one entry of spec['models']."""
    layers = [{"type": L["type"], "config": L.get("config", {}),
               "W": {k: unpack(v) for k, v in (L.get("weights") or {}).items()}} for L in m["layers"]]
    sc = m.get("scaler")
    scaler = (unpack(sc["mean"]).reshape(-1), unpack(sc["std"]).reshape(-1)) if sc else None
    return {"name": m["name"], "subjects": m.get("subjects"), "layers": layers, "scaler": scaler}


def forward(model: dict, X: np.ndarray) -> np.ndarray:
    """X: (n, window, n_features) raw features -> (n, n_classes) probabilities."""
    x = np.asarray(X, np.float32)
    if model["scaler"] is not None:
        x = (x - model["scaler"][0]) / model["scaler"][1]
    for layer in model["layers"]:
        x = apply_layer(layer, x)
    return x
