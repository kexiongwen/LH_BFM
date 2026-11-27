"""Run the two LH_BFM demo designs with matched CAVI and RSR-CAVI starts.

From the project root, run `python -m examples.rsr_comparison`. Each completed
fit is saved separately and reused on restart when its settings and dataset
match. Use `--refit` or a fresh output directory to repeat the measurements.
"""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import platform
import tempfile
import time
from unittest.mock import patch

import jax
import jaxlib
import numpy as np
from scipy.special import gammaln
from scipy.stats import uniform

from bfm import CaviBFM
from examples.cavi_precision_comparison import _estimation_metrics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "examples" / "results" / "rsr_comparison"
METHODS = ("cavi", "rsr")
STARTS = ("spectral_varimax", "standard_normal")
PRIMARY_THRESHOLD = 1e-4
NOTEBOOK_THRESHOLD = 1e-2


def demo_data(demo):
    """Use the legacy RandomState stream from the original simulation notebook."""
    seed = {1: 11, 2: 12}[demo]
    rng = np.random.RandomState(seed)
    n, p, r = 100, (1956 if demo == 1 else 1000), 5
    if demo == 1:
        loading = np.zeros((p, r))
        for j in range(r):
            loading[364 * j:364 * j + 500, j] = 1.0
        noise = np.ones(p)
    else:
        loading = rng.binomial(1, 1 / 3, (p, r)) * rng.rand(p, r)
        # The notebook uses SciPy's affine transformation of its unit draw.
        # A one-ulp change here can flip SVD signs in multivariate_normal.
        noise = uniform.rvs(loc=0.1, scale=0.9, size=p, random_state=rng)
    covariance = loading @ loading.T + np.diag(noise)
    X = rng.multivariate_normal(np.zeros(p), covariance, n)
    return X, loading, noise, covariance


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


@contextmanager
def capture_initial_state():
    """Fingerprint the actual state at the common entry to the recurrence."""
    driver = importlib.import_module("bfm._vi.VI")
    make_carry = driver._make_carry
    digests = {}

    def capture(state):
        for name in ("mu", "V", "W", "Phi", "beta", "m", "rho"):
            digests[name] = array_hash(state[name])
        return make_carry(state)

    with patch.object(driver, "_make_carry", capture):
        yield digests


def atomic_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
        temp = Path(f.name)
    temp.replace(path)


def write_table(path, rows):
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
        temp = Path(f.name)
    temp.replace(path)


def save_comparison(output):
    """Publish each four-fit table once both paired starts have been checked."""
    full_rows = []
    for demo in (1, 2):
        directory = output / f"demo{demo}"
        if not all((directory / f"{method}_{start}.json").exists()
                   for start in STARTS for method in METHODS):
            continue
        rows = []
        for start in STARTS:
            previous = None
            for method in METHODS:
                path = directory / f"{method}_{start}.json"
                result = json.loads(path.read_text())
                fit, metrics = result["fit"], result["metrics"]
                key = (result["data_sha256"], result["configuration"]["fit"],
                       result["initial_state_sha256"], fit["initial_elbo"])
                if previous is not None and key != previous:
                    raise ValueError(f"Paired runs disagree on inputs for demo {demo}, {start}")
                previous = key
                counts = metrics["covariance_support"][str(PRIMARY_THRESHOLD)]
                rows.append({
                    "demo": demo, "method": method, "initialization": start,
                    "converged": fit["converged"], "stop_reason": fit["stop_reason"],
                    "n_iter": fit["n_iter"], "initial_elbo": fit["initial_elbo"],
                    "final_elbo": fit["final_elbo"],
                    "final_state_elbo_float64": fit.get("final_state_elbo_float64"),
                    "fit_wall_sec": fit["fit_wall_sec"],
                    "initialization_sec": fit["initialization_sec"],
                    "compile_sec": fit["compile_sec"], "runtime_sec": fit["runtime_sec"],
                    "factors_credible_95": metrics["n_factors_credible"],
                    "factors_linf_0.1": metrics["n_factors_linf"],
                    "covariance_frobenius": metrics["covariance_posterior_mean_frobenius"],
                    "covariance_relative_frobenius": metrics["covariance_posterior_mean_relative_frobenius"],
                    "covariance_threshold": PRIMARY_THRESHOLD, **counts,
                    "noise_mae": metrics["noise_mae"],
                    "rsr_sweeps_accepted": result["rsr"]["sweeps_accepted"] if result["rsr"] else None,
                })
        write_table(directory / "comparison.csv", rows)
        full_rows.extend(rows)
    if len(full_rows) == 8:
        write_table(output / "comparison.csv", full_rows)


def inference_sources():
    sources = sorted((ROOT / "bfm").rglob("*.py"))
    sources.extend((Path(__file__), ROOT / "examples" / "cavi_precision_comparison.py"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources}


def read_fit(path, config, hashes):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record["configuration"] != config or record["data_sha256"] != hashes:
        raise ValueError(f"Existing result has different settings or data: {path}")
    return record


def final_state_elbo(model, X):
    """Independently evaluate the physical variational state in NumPy float64."""
    # Match the data seen by the fitted JAX recurrence before promoting it.
    Xc = (X - model.x_offset_).astype(model.dtype_).astype(np.float64)
    mu, V, W, Phi, beta = (np.asarray(x, dtype=np.float64) for x in
                           (model.mu_, model.V_, model.W_, model.Phi_, model.beta_))
    n, p = Xc.shape
    K = mu.shape[1]
    k = np.arange(1, K + 1, dtype=np.float64)
    ak = model.a + k ** model.c1
    bk = k ** (-model.c2)
    A = ak + 2 * p
    alpha = model.a_sigma + n / 2
    mass = bk + np.sum((mu**2 + V.diagonal(axis1=1, axis2=2))**0.25, axis=0)
    T = W.T @ W + n * Phi
    residual = ((Xc - W @ mu.T)**2).sum(axis=0)
    residual += n * np.einsum("jk,kl,jl->j", mu, Phi, mu)
    residual += np.einsum("jkl,lk->j", V, T)
    optimal_beta = model.b_sigma + residual / 2
    logdet_V = 2 * np.log(np.linalg.cholesky(V).diagonal(axis1=1, axis2=2)).sum()
    logdet_Phi = 2 * np.log(np.diag(np.linalg.cholesky(Phi))).sum()
    log2pi = np.log(2 * np.pi)
    constant = (p * (gammaln(alpha) - gammaln(model.a_sigma) + model.a_sigma*np.log(model.b_sigma))
                - 0.5*n*p*log2pi + 0.5*p*K*(1 + log2pi) + 0.5*n*K
                + np.sum(gammaln(A) - gammaln(ak) + ak*np.log(bk) - p*np.log(4.)))
    return float(constant + alpha * np.sum((beta - optimal_beta) / beta - np.log(beta))
                 + 0.5*(logdet_V + n*logdet_Phi - np.trace(T)) - A @ np.log(mass))


def summarize_rsr(model):
    diagnostics = model.rsr_diagnostics_
    accepted = np.asarray(diagnostics["accepted"], dtype=bool)
    gains = np.asarray(diagnostics["rsr_gain"], dtype=np.float64)
    if accepted.shape != (model.n_iter_,) or gains.shape != accepted.shape:
        raise ValueError("RSR diagnostics do not correspond to completed outer sweeps")
    if not np.isfinite(gains).all() or np.any(gains < 0):
        raise ValueError("Invalid accepted RSR gain")
    bound_valid = np.asarray(diagnostics["bound_valid"], dtype=bool)
    gaps = np.asarray(diagnostics["rotation_gap"], dtype=float)
    options = model._driver_options(np.dtype(model.dtype_))["_rsr_options"]
    return {
        "rotation_max_sweeps": int(model.rotation_max_sweeps),
        "scale_max_iter": int(model.scale_max_iter),
        "polish_steps": int(model.polish_steps),
        "rotation_tol": options.rotation_tol,
        "scale_tol": options.scale_tol,
        "sweeps_accepted": int(accepted.sum()),
        "sweeps_without_accepted_expansion": int((~accepted).sum()),
        "positive_gain_sweeps": int((gains > 0).sum()),
        "total_gain": float(gains.sum()),
        "final_gain": float(gains[-1]),
        "accepted_pairs_in_proposals": int(np.asarray(diagnostics["accepted_pairs"]).sum()),
        "final_cavi_gain": float(np.asarray(diagnostics["cavi_gain"])[-1]),
        "final_scale_certified_fraction": float(np.asarray(diagnostics["scale_certified"])[-1].mean()),
        "valid_rotation_bounds": int(bound_valid.sum()),
        "final_rotation_gap": float(gaps[-1]) if bound_valid[-1] else None,
    }


def fit_one(method, start, data, config, hashes, path):
    X, loading, noise, covariance = data
    if method == "rsr":
        from bfm import RsrBFM
        model_class = RsrBFM
    else:
        model_class = CaviBFM
    estimator = model_class(**config["fit"])
    sources = inference_sources()
    print(f"Fitting demo {config['demo']} / {method} / {start}", flush=True)
    started = time.perf_counter()
    with capture_initial_state() as initial:
        estimator.fit(X)
    wall = time.perf_counter() - started
    if len(initial) != 7 or estimator.initialization_method_ != start:
        raise RuntimeError("Fit did not use the requested initialization")
    metrics = _estimation_metrics(estimator, loading, noise, covariance, 0.1)
    metrics["covariance_support"] = {}
    for threshold in (PRIMARY_THRESHOLD, NOTEBOOK_THRESHOLD):
        counts = estimator.covariance_sparsity_metrics(covariance, threshold=threshold)
        if sum(counts[k] for k in ("tp", "fp", "fn", "tn")) != X.shape[1]*(X.shape[1]-1)//2:
            raise RuntimeError("Covariance support counts do not exhaust the off-diagonal pairs")
        metrics["covariance_support"][str(threshold)] = {
            k: v if np.isfinite(v) else None for k, v in counts.items()
        }
    elbo = np.asarray(estimator.elbo_, dtype=float)
    checked_elbo = final_state_elbo(estimator, X)
    if len(elbo) != estimator.n_iter_ + 1 or not np.isfinite(elbo).all():
        raise RuntimeError("Invalid ELBO trace")
    record = {
        "configuration": config,
        "data_sha256": hashes,
        "initial_state_sha256": initial,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "jax": jax.__version__, "jaxlib": jaxlib.__version__,
                        "platform": platform.platform(), "backend": estimator.backend_,
                        "device": estimator.device_},
        "source_sha256": sources,
        "fit": {"n_iter": estimator.n_iter_, "stop_reason": estimator.stop_reason_,
                "converged": estimator.converged_, "execution_mode": estimator.execution_mode_,
                "dtype": estimator.dtype_, "initial_elbo": float(elbo[0]),
                "final_elbo": float(elbo[-1]), "final_state_elbo_float64": checked_elbo,
                "elbo_float32_minus_float64": float(elbo[-1] - checked_elbo),
                "last_elbo_increment": float(elbo[-1] - elbo[-2]),
                "minimum_elbo_increment": float(np.diff(elbo).min()),
                "initialization_sec": estimator.initialization_sec_,
                "compile_sec": estimator.compile_sec_, "runtime_sec": estimator.runtime_sec_,
                "fit_wall_sec": wall},
        "metrics": metrics,
        "rsr": summarize_rsr(estimator) if method == "rsr" else None,
    }
    atomic_json(path, record)
    print(f"Saved {path} ({estimator.n_iter_} sweeps, {wall:.1f} seconds)", flush=True)
    return record


def run(args):
    for demo in args.demo:
        data = demo_data(demo)
        hashes = dict(zip(("X", "loadings", "variances", "covariance"), map(array_hash, data)))
        for start in args.start:
            for method in args.method:
                config = {
                    "demo": demo, "data_seed": 10+demo, "true_rank": 5,
                    "method": method, "shape": list(data[0].shape),
                    "fit": {"K": 50, "a": 10., "c1": 2.3, "c2": 1., "a_sigma": 1.,
                            "b_sigma": 1., "center": demo == 2, "precision": "float32",
                            "init_method": start, "init_seed": 2026, "max_iter": None,
                            "tol": 0.1},
                }
                path = args.output / f"demo{demo}" / f"{method}_{start}.json"
                record = read_fit(path, config, hashes)
                if record is None or args.refit:
                    record = fit_one(method, start, data, config, hashes, path)
                else:
                    print(f"Reusing {path}", flush=True)
                other = "rsr" if method == "cavi" else "cavi"
                matched = read_fit(path.with_name(f"{other}_{start}.json"),
                                   {**config, "method": other}, hashes)
                if matched and (record["initial_state_sha256"] != matched["initial_state_sha256"]
                                or record["fit"]["initial_elbo"] != matched["fit"]["initial_elbo"]):
                    raise RuntimeError(f"Initial states differ for demo {demo} / {start}")
    save_comparison(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=int, nargs="+", choices=(1, 2), default=(1, 2))
    parser.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--start", nargs="+", choices=STARTS, default=STARTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--refit", action="store_true", help="Repeat selected fits and replace their records")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
