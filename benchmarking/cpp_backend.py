"""
Predictions of the stencil models with the C++ / Kokkos forward pass
(models/forward_pass_c/predict.cpp, built by models/forward_pass_c/build_and_run.sh, GPU=1 for
CUDA) instead of JAX, for the true-vs-pred benchmarks (--backend cpp).

The model's weights are exported next to the pickle (<model dir>/cpp/weights.bin, rewritten
when the pickle is newer), the raw inputs written to a temporary file, the predict binary
run on them and its outputs read back.  The inputs are the cached frames as the JAX code
gets them, before normalisation and padding (the C++ does both), and for the gate before the
derived features (the C++ builds them).
"""

import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.forward_pass_c.export_weights import model_nets, write_weights  # noqa: E402

BINARY = Path(os.environ.get("SN_PREDICT", ROOT / "models/forward_pass_c/build_gpu/predict"))


def weights_file(kind, m, model_path):
    """<model dir>/cpp/weights.bin for the pickled model m at model_path, exported if missing
    or older than the pickle."""
    path = Path(model_path).resolve().parent / "cpp" / "weights.bin"
    if not path.exists() or path.stat().st_mtime < Path(model_path).stat().st_mtime:
        path.parent.mkdir(exist_ok=True)
        write_weights(path, m, model_nets(kind, m))
    return path


def run(kind, m, model_path, X):
    """Raw C++ outputs (frames, n_out, nz, ny, nx) for raw inputs X (frames, C, nz, ny, nx)."""
    if not BINARY.exists():
        raise FileNotFoundError(f"{BINARY} not built: GPU=1 models/forward_pass_c/build_and_run.sh")
    X = np.ascontiguousarray(X, np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        x_path, y_path = Path(tmp) / "x.bin", Path(tmp) / "y.bin"
        with open(x_path, "wb") as f:
            np.array(X.shape, np.int32).tofile(f)
            X.tofile(f)
        res = subprocess.run([str(BINARY), kind, str(weights_file(kind, m, model_path)),
                              str(x_path), str(y_path)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"{BINARY} failed:\n{res.stdout}{res.stderr}")
        print(f"[cpp] {res.stdout.strip()}")
        with open(y_path, "rb") as f:
            shape = np.fromfile(f, np.int32, 5)
            return np.fromfile(f, np.float32).reshape(shape)


def sigmoid(z):
    return 1 / (1 + np.exp(-z.astype(np.float64)))


def gate_probability(m, model_path, X):
    """Gate probability (frames, nz, ny, nx) from the 6 cached fields X (gate_model base_channels)."""
    return sigmoid(run("gate", m, model_path, X)[:, 0]).astype(np.float32)


def cooling_predict(m, model_path, X, Y):
    """As cooling_model.predict: z (frames, nz, ny, nx) and the gate channel it was given, the
    true gate or, if the model was trained on one, the C++ gate model's prediction (p > 0.5)."""
    from models.cooling_model import gate_input
    if m["gate_model"] is None:
        gate = np.asarray(gate_input(X, Y, m["k_cut"]))[:, 0]
    else:
        with open(m["gate_model"], "rb") as f:
            mg = pickle.load(f)
        gate = (gate_probability(mg, m["gate_model"], np.asarray(X)) > 0.5).astype(np.float32)
    x = np.concatenate([np.asarray(X), gate[:, None]], axis=1)
    return run("cooling", m, model_path, x)[:, 0], gate


def rvv_predict(m, model_path, X):
    """z (frames, nz, ny, nx, 6), f (frames, nz, ny, nx) and S (frames, nz, ny, nx, 3, 3)."""
    y = run("rvv", m, model_path, X)
    z, f, s6 = np.moveaxis(y[:, :6], 1, -1), y[:, 6], y[:, 7:]
    S = np.empty(f.shape + (3, 3), np.float32)
    for c, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
        S[..., i, j] = S[..., j, i] = s6[:, c]
    return z, f, S
