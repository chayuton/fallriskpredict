"""
Export trained Keras models (.keras / .h5) to web_model.json, so the web app can compute the
GRU probabilities in the browser (no Python on the server, files never leave your computer).

  # one model (e.g. trained on your main dataset, applied to an external dataset)
  python export_web_model.py --model models/final.keras --out web_model.json

  # LOSO folds from loso.py: every subject is scored by the fold that held it out
  python export_web_model.py --loso-dir models/loso --out web_model.json
  python export_web_model.py --loso-dir models/loso --model models/final.keras --out web_model.json
      (--model is then used for subjects that appear in no fold)

  --scaler my_scaler.npz     mean/std for --model if your pipeline standardises features
  --features-from frames.csv take the feature column order from this file (as loso.py does);
                             default: config.FEATURE_COLS, else lm0_x, lm0_y, lm0_z, lm0_v, ... lm32_v
  --check-frames frames.csv  also compare against Keras on real windows from this file

Class names, positive classes and the window length come from config.py, as in loso.py.
Every exported model is checked against keras.predict(); export stops if the outputs differ.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

import config as C  # noqa: E402
import webmodel as W  # noqa: E402

# config keys kept per layer type (everything else is training-only)
KEEP = {
    "GRU": ["units", "activation", "recurrent_activation", "use_bias", "reset_after",
            "return_sequences", "go_backwards"],
    "LSTM": ["units", "activation", "recurrent_activation", "use_bias", "return_sequences", "go_backwards"],
    "SimpleRNN": ["units", "activation", "use_bias", "return_sequences", "go_backwards"],
    "Dense": ["units", "activation", "use_bias"],
    "Activation": ["activation"],
    "BatchNormalization": ["epsilon", "axis", "center", "scale"],
    "LayerNormalization": ["epsilon", "axis", "center", "scale"],
    "Conv1D": ["filters", "kernel_size", "strides", "padding", "dilation_rate", "activation", "use_bias",
               "data_format", "groups"],
}
TOL = 1e-4


def default_features(n: int) -> list[str]:
    if C.FEATURE_COLS:
        return list(C.FEATURE_COLS)
    cols = [C.LANDMARK_COL_FMT.format(idx=i, axis=a) for i in range(33) for a in "xyzv"]
    if n != len(cols):
        raise SystemExit(f"model expects {n} features; pass --features-from frames.csv "
                         "(the file the model was trained on) or set FEATURE_COLS in config.py")
    return cols


def _act(v):
    if isinstance(v, dict):                     # serialized activation object
        v = (v.get("config") or {}).get("name") or v.get("class_name")
    v = str(v).lower() if v is not None else "linear"
    if v not in W.ACTIVATIONS:
        raise SystemExit(f"activation '{v}' is not supported in the browser")
    return v


def export_layer(layer) -> dict:
    typ = type(layer).__name__
    if typ not in W.SUPPORTED:
        raise SystemExit(f"layer {layer.name} ({typ}) is not supported in the browser. Supported: "
                         + ", ".join(sorted(W.SUPPORTED)))
    cfg = layer.get_config()
    out = {k: cfg[k] for k in KEEP.get(typ, []) if k in cfg}
    for k in ("activation", "recurrent_activation"):
        if k in out:
            out[k] = _act(out[k])
    if typ in ("BatchNormalization", "LayerNormalization"):
        ax = out.pop("axis")
        ax = ax if isinstance(ax, (list, tuple)) else [ax]
        if list(ax) not in ([-1], [len(layer.input.shape) - 1]):
            raise SystemExit(f"{layer.name}: only normalisation over the last axis is supported")
        out.pop("center", None), out.pop("scale", None)
    if typ == "Conv1D":
        if out.get("data_format", "channels_last") != "channels_last" or out.get("groups", 1) != 1:
            raise SystemExit(f"{layer.name}: only channels_last, groups=1 Conv1D is supported")
        for k in ("kernel_size", "strides", "dilation_rate"):
            out[k] = int(np.ravel(out[k])[0])
        out.pop("data_format", None), out.pop("groups", None)
    if typ in W.RNN:
        for k in ("stateful", "unroll"):
            if cfg.get(k):
                raise SystemExit(f"{layer.name}: {k}=True is not supported")
    weights = {}
    for v in layer.weights:
        name = v.name.split("/")[-1].split(":")[0]
        if name in weights:
            raise SystemExit(f"{layer.name}: duplicate weight name {name}")
        weights[name] = W.pack(np.asarray(v.numpy() if hasattr(v, "numpy") else v))
    return {"type": typ, "name": layer.name, "config": out, "weights": weights}


def check_graph(model):
    """Only plain chains (each layer feeds the next) can be exported."""
    from tensorflow import keras
    if isinstance(model, keras.Sequential):
        return
    own = getattr(model, "_nodes", None)
    prev = None
    for layer in model.layers:
        nodes = [n for n in getattr(layer, "_inbound_nodes", []) if own is None or n in own]
        if len(nodes) > 1:
            raise SystemExit(f"layer {layer.name} is used more than once; only simple chains are supported")
        if prev is not None and nodes:
            parents = [t._keras_history[0] for t in nodes[0].input_tensors]
            if len(parents) != 1 or parents[0] is not prev:
                raise SystemExit(f"layer {layer.name} does not take the previous layer as its only input; "
                                 "only simple chains (Sequential or linear Functional models) are supported")
        prev = layer


def export_model(path, scaler_path, subjects, window, n_feat_expected=None):
    from tensorflow import keras
    model = keras.models.load_model(path, compile=False)
    if len(model.inputs) != 1 or len(model.outputs) != 1:
        raise SystemExit(f"{path}: model must have one input and one output")
    shape = tuple(model.inputs[0].shape)
    if len(shape) != 3 or (shape[1] is not None and shape[1] != window):
        raise SystemExit(f"{path}: input shape {shape}, expected (None, {window}, n_features); check WINDOW")
    n_feat = int(shape[2])
    if n_feat_expected is not None and n_feat != n_feat_expected:
        raise SystemExit(f"{path}: {n_feat} input features, expected {n_feat_expected}")
    k_out = int(model.outputs[0].shape[-1])
    if k_out != len(C.CLASS_NAMES):
        raise SystemExit(f"{path}: {k_out} outputs but CLASS_NAMES has {len(C.CLASS_NAMES)}")
    check_graph(model)
    layers = [export_layer(L) for L in model.layers if type(L).__name__ != "InputLayer"]
    if not layers or layers[-1]["config"].get("activation") != "softmax":
        print(f"  note: {Path(path).name} does not end in softmax; outputs are used as probabilities as-is")
    scaler = None
    if scaler_path:
        sc = np.load(scaler_path)
        scaler = {"mean": W.pack(np.ravel(sc["mean"])), "std": W.pack(np.ravel(sc["std"]))}
        if np.ravel(sc["mean"]).size != n_feat:
            raise SystemExit(f"{scaler_path}: scaler has {np.ravel(sc['mean']).size} features, model {n_feat}")
    entry = {"name": Path(path).name, "subjects": subjects, "scaler": scaler,
             "input_shape": [window, n_feat], "layers": layers}
    return entry, model, n_feat


def verify(entry, model, X, label):
    ref = model.predict(X if entry["scaler"] is None else
                        (X - W.unpack(entry["scaler"]["mean"])) / W.unpack(entry["scaler"]["std"]),
                        batch_size=1024, verbose=0)
    got = W.forward(W.decode_model(entry), X)
    err = float(np.max(np.abs(ref - got)))
    if not np.isfinite(err) or err > TOL:
        raise SystemExit(f"{entry['name']}: browser maths differs from Keras on {label} (max |diff| {err:.2e})")
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="single model, or default model for subjects outside --loso-dir")
    ap.add_argument("--scaler", help=".npz with mean/std for --model")
    ap.add_argument("--loso-dir", help="models/<mode> from loso.py (contains fold_info.json)")
    ap.add_argument("--features-from", help="frames.csv whose column order the model was trained on")
    ap.add_argument("--check-frames", help="frames.csv to verify on real windows (first 2000 windows)")
    ap.add_argument("--out", default="web_model.json")
    args = ap.parse_args()
    if not args.model and not args.loso_dir:
        ap.error("give --model and/or --loso-dir")

    window = C.WINDOW
    jobs = []   # (model path, scaler path, subjects)
    if args.loso_dir:
        d = Path(args.loso_dir)
        info = json.loads((d / "fold_info.json").read_text(encoding="utf-8"))
        if int(info.get("window", window)) != window:
            raise SystemExit(f"fold_info.json window {info['window']} != config.WINDOW {window}")
        if info.get("class_names") and list(info["class_names"]) != list(C.CLASS_NAMES):
            raise SystemExit(f"fold_info.json class_names {info['class_names']} != CLASS_NAMES {C.CLASS_NAMES}")
        for fold in info["folds"].values():
            jobs.append((d / fold["model"], d / fold["scaler"] if fold.get("scaler") else None,
                         [str(s) for s in fold["test_subjects"]]))
    if args.model:
        jobs.append((Path(args.model), Path(args.scaler) if args.scaler else None, None))

    features, X_real = None, None
    if args.features_from or args.check_frames:
        from data import feature_columns, load_frames, make_windows
        import pandas as pd
        if args.features_from:
            head = pd.read_csv(args.features_from, nrows=5)
            features = feature_columns(head)
        if args.check_frames:
            df = load_frames(args.check_frames)
            feats = features or feature_columns(df)
            features = features or feats
            X_real, _, _ = make_windows(df, feats, with_labels=False)
            X_real = X_real[np.linspace(0, len(X_real) - 1, min(2000, len(X_real))).astype(int)]

    rng = np.random.default_rng(0)
    models, n_feat = [], None
    for path, spath, subjects in jobs:
        entry, model, n_feat = export_model(path, spath, subjects, window, n_feat)
        if features is None:
            features = default_features(n_feat)
        elif len(features) != n_feat:
            raise SystemExit(f"{len(features)} feature columns but the model expects {n_feat}")
        X_rand = rng.normal(0.5, 0.3, (256, window, n_feat)).astype(np.float32)
        msg = f"random {verify(entry, model, X_rand, 'random input'):.1e}"
        if X_real is not None:
            msg += f", real {verify(entry, model, X_real, 'real windows'):.1e}"
        who = "default" if subjects is None else ", ".join(subjects)
        print(f"  {path.name}: {len(entry['layers'])} layers, subjects [{who}], max |diff| vs Keras: {msg}")
        models.append(entry)

    spec = {"format": W.FORMAT, "version": W.VERSION,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "class_names": list(C.CLASS_NAMES), "positive_classes": list(C.POSITIVE_CLASSES),
            "window": window, "features": features, "models": models}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(spec, separators=(",", ":")), encoding="utf-8")
    size = Path(args.out).stat().st_size / 1e6
    print(f"wrote {args.out} ({len(models)} model(s), {size:.2f} MB). Upload it in the web app under "
          "'คำนวณค่าทำนายจากโมเดล Keras'.")


if __name__ == "__main__":
    main()
