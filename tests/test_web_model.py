"""Browser model engine: public/keras-engine.js must match webmodel.py (and webmodel.py must match Keras).
  python -m pytest tests/test_web_model.py   (or python tests/test_web_model.py)
The JavaScript check needs Node; the Keras check needs TensorFlow. Missing tools -> that check is skipped."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import webmodel as W  # noqa: E402

WIN, NF, K = 15, 12, 3
rng = np.random.default_rng(0)


def rnd(*shape):
    return rng.normal(0, 0.4, shape).astype(np.float32)


def rnn(typ, n_in, u, **cfg):
    g = {"GRU": 3, "LSTM": 4, "SimpleRNN": 1}[typ]
    w = {"kernel": rnd(n_in, g * u), "recurrent_kernel": rnd(u, g * u)}
    w["bias"] = rnd(2, g * u) if typ == "GRU" and cfg.get("reset_after", True) else rnd(g * u)
    base = {"units": u, "activation": "tanh", "return_sequences": False, "go_backwards": False}
    if typ != "SimpleRNN":
        base["recurrent_activation"] = "sigmoid"
    return {"type": typ, "config": {**base, **cfg}, "weights": w}


def dense(n_in, u, act):
    return {"type": "Dense", "config": {"units": u, "activation": act}, "weights": {"kernel": rnd(n_in, u), "bias": rnd(u)}}


def spec_of(models):
    out = []
    for name, subjects, layers, scaler in models:
        out.append({"name": name, "subjects": subjects, "layers": [
            {**L, "weights": {k: W.pack(v) for k, v in L["weights"].items()}} for L in layers],
            "scaler": {"mean": W.pack(scaler[0]), "std": W.pack(scaler[1])} if scaler else None})
    return {"format": W.FORMAT, "version": 1, "class_names": ["a", "b", "c"], "positive_classes": ["b"],
            "window": WIN, "features": [f"f{i}" for i in range(NF)], "models": out}


ARCHS = {
    "paper_gru": [rnn("GRU", NF, 16, return_sequences=True), {"type": "Dropout", "config": {}, "weights": {}},
                  rnn("GRU", 16, 8), dense(8, 8, "relu"), dense(8, K, "softmax")],
    "lstm_bn_ln": [{"type": "BatchNormalization", "config": {"epsilon": 1e-3}, "weights": {
                       "gamma": rnd(NF), "beta": rnd(NF), "moving_mean": rnd(NF), "moving_variance": np.abs(rnd(NF)) + .5}},
                   rnn("LSTM", NF, 8, return_sequences=True, go_backwards=True),
                   {"type": "LayerNormalization", "config": {"epsilon": 1e-3}, "weights": {"gamma": rnd(8), "beta": rnd(8)}},
                   rnn("GRU", 8, 6, reset_after=False, recurrent_activation="hard_sigmoid"), dense(6, K, "softmax")],
    "conv_rnn": [{"type": "Conv1D", "config": {"filters": 6, "kernel_size": 3, "strides": 1, "padding": "causal",
                                                "dilation_rate": 2, "activation": "gelu"},
                  "weights": {"kernel": rnd(3, NF, 6), "bias": rnd(6)}},
                 rnn("SimpleRNN", 6, 5, return_sequences=True), {"type": "GlobalAveragePooling1D", "config": {}, "weights": {}},
                 dense(5, 4, "swish"), {"type": "Activation", "config": {"activation": "elu"}, "weights": {}},
                 dense(4, K, "softmax")],
    "dense_first": [dense(NF, 7, "leaky_relu"), rnn("GRU", 7, 5, return_sequences=True),
                    {"type": "Flatten", "config": {}, "weights": {}}, dense(WIN * 5, K, "softmax")],
}


def _node(spec_path, F, subject):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        F.astype("<f4").tofile(f.name)
    try:
        out = subprocess.check_output(["node", os.path.join(ROOT, "tests", "run_engine.js"), spec_path, f.name,
                                       str(len(F)), str(F.shape[1]), subject])
    finally:
        os.unlink(f.name)
    return json.loads(out)


def test_engine_matches_numpy():
    if not shutil.which("node"):
        print("skip: node not installed")
        return
    scaler = (rnd(NF), np.abs(rnd(NF)) + 0.5)
    models = [(f"{k}_S1", ["S1"], layers, scaler) for k, layers in ARCHS.items()]
    F = rng.normal(0.5, 0.3, (60, NF)).astype(np.float32)
    F[20:25] = 0                                   # undetected frames
    X = np.lib.stride_tricks.sliding_window_view(F, WIN, axis=0).transpose(0, 2, 1)
    with tempfile.TemporaryDirectory() as d:
        for name, subj, layers, sc in models:
            spec = spec_of([(name, subj, layers, sc), ("default", None, ARCHS["paper_gru"], None)])
            path = os.path.join(d, "m.json")
            with open(path, "w") as f:
                json.dump(spec, f)
            ref = W.forward(W.decode_model(spec["models"][0]), X)
            js = _node(path, F, "S1")
            assert js["model"] == name
            err = np.abs(np.array(js["p"]).reshape(ref.shape) - ref).max()
            assert err < 1e-5, f"{name}: max |diff| {err}"
            # a subject outside the folds goes to the default model
            assert _node(path, F, "S9")["model"] == "default"


def test_export_matches_keras():
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from tensorflow import keras
    except ImportError:
        print("skip: tensorflow not installed")
        return
    from model import build_gru
    import config as C
    with tempfile.TemporaryDirectory() as d:
        m = build_gru(C.WINDOW, 132, len(C.CLASS_NAMES))
        for w in m.weights:
            w.assign(rng.normal(0, 0.3, w.shape).astype("float32"))
        m.save(os.path.join(d, "S1.keras"))
        np.savez(os.path.join(d, "S1_scaler.npz"), mean=rnd(132), std=np.abs(rnd(132)) + 0.5)
        with open(os.path.join(d, "fold_info.json"), "w") as f:
            json.dump({"window": C.WINDOW, "class_names": C.CLASS_NAMES,
                       "folds": {"S1": {"test_subjects": ["S1"], "model": "S1.keras", "scaler": "S1_scaler.npz"}}}, f)
        out = os.path.join(d, "web_model.json")
        subprocess.check_call([sys.executable, os.path.join(ROOT, "export_web_model.py"), "--loso-dir", d, "--out", out],
                              cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        spec = W.load(out)
        assert spec["models"][0]["subjects"] == ["S1"] and spec["models"][0]["scaler"]
        assert len(spec["features"]) == 132 and spec["features"][0] == "lm0_x" and spec["features"][-1] == "lm32_v"
        X = rng.normal(0.5, 0.3, (64, C.WINDOW, 132)).astype(np.float32)
        sc = np.load(os.path.join(d, "S1_scaler.npz"))
        ref = keras.models.load_model(os.path.join(d, "S1.keras"), compile=False).predict(
            (X - sc["mean"]) / sc["std"], verbose=0)
        assert np.abs(W.forward(W.decode_model(spec["models"][0]), X) - ref).max() < 1e-4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
