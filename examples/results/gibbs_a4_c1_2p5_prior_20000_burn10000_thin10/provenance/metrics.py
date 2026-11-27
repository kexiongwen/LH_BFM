"""Calculate the two Gibbs demo summaries using all retained draws; run from LH_BFM."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bfm import GibbsBFM
from bfm._gs.ESS import ess
from bfm._posterior import covariance_sparsity_metrics, montecarlo_sigma_mean
from examples.rsr_comparison import array_hash, atomic_json


STAGING = Path(__file__).resolve().parent
RESULTS = Path("examples/results")
BASELINE = RESULTS / "gibbs_a4_c1_2p5_spectral_varimax_10000_burn5000_thin10"
OUTPUT = RESULTS / "gibbs_a4_c1_2p5_prior_20000_burn10000_thin10"
THRESHOLDS = (1e-4, 1e-2)


def validate_metadata(metadata, demo):
    ref = json.loads((BASELINE / f"demo{demo}" / "gibbs.json").read_text())
    old = ref["configuration"]
    old_options = old["fit"]
    p = {1:1956, 2:1000}[demo]
    if (old["demo"] != demo or old["shape"] != [100, p] or old["data_seed"] != 10+demo
            or old["method"] != "gibbs" or old["true_rank"] != 5
            or old_options["init_method"] != "spectral_varimax"
            or (old_options["a"], old_options["c1"], old_options["K"]) != (4, 2.5, 50)
            or (old_options["n_iter"], old_options["burn_in"], old_options["thin"]) != (10000,5000,10)
            or ref["fit"]["n_draws"] != 500):
        raise ValueError("Unexpected archived spectral configuration")
    config = metadata["configuration"]
    expected = dict(old, fit=dict(old_options, init_method="prior", n_iter=20000, burn_in=10000))
    if config != expected:
        raise ValueError("Prior and spectral configurations differ outside initialization and chain length")
    old_hashes = ref["data_sha256"]
    observed_hashes = metadata["data_sha256"]
    hash_names = {"X", "loadings", "variances", "covariance"}
    if set(old_hashes) != hash_names or set(observed_hashes) != hash_names:
        raise ValueError("Unexpected dataset digest fields")
    if any(old_hashes[field] != observed_hashes[field]
           for field in ("loadings", "variances", "covariance")):
        raise ValueError("Simulation truth digests differ from archived spectral run")
    dx = metadata["dataset_comparison"]
    if (dx["historical_x_sha256"] != old_hashes["X"]
            or dx["observed_x_sha256"] != observed_hashes["X"]
            or dx["observed_x_exact_match"] is not (old_hashes["X"] == observed_hashes["X"])
            or dx["truth_hashes_match"] is not True or not dx["dataset_generator"]):
        raise ValueError("Inconsistent regenerated-observation provenance")
    realized = metadata["fit"]
    init = realized["initialization"]
    options = expected["fit"]
    kept = (options["n_iter"]-options["burn_in"]) // options["thin"]
    if (realized["n_draws"] != kept or realized["dtype"] != "float32"
            or realized["gamma_mode"] != ref["fit"]["gamma_mode"] or realized["seed"] != options["seed"]
            or (init["method"], init["seed"], init["precision"]) != ("prior", options["init_seed"], "float32")):
        raise ValueError("Runtime settings do not agree with requested draws, initialization, and seed")
    return old["shape"][0], p, options["K"], kept


def ess_summary(values, n_draws):
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid per-entry bulk ESS values")
    return {"min": float(values.min()), "median": float(np.median(values)),
            "mean": float(values.mean()), "max": float(values.max()),
            "n_entries": int(values.size), "n_below_400": int((values < 400).sum()),
            "n_draws": n_draws}


def raw_diagnostics(B, sigma2, block_rows=24):
    S, p, K = B.shape
    active_counts = np.zeros(K, np.int64)
    loading_ess = np.empty((p, K))
    noise_ess = np.empty(p)
    for lo in range(0, p, block_rows):
        hi = min(lo+block_rows, p)
        draws = np.ascontiguousarray(B[:, lo:hi])
        noise = np.ascontiguousarray(sigma2[:, lo:hi])
        if not (np.isfinite(draws).all() and np.isfinite(noise).all() and (noise > 0).all()):
            raise ValueError(f"Invalid Gibbs draws at features {lo} to {hi}")
        fitted = GibbsBFM(K)
        fitted.B_samples_ = draws
        fitted._B_hat = draws.mean(axis=0, dtype=np.float64)
        active = fitted.active_entries(level=.95, interval="hpd", use_aligned=False)
        effective = ess(draws, noise, method="bulk")
        if (active.shape != (hi-lo, K) or effective["B"].shape != active.shape
                or effective["sigma2"].shape != (hi-lo,)):
            raise ValueError("Unexpected HPD/ESS shape")
        active_counts += active.sum(axis=0)
        loading_ess[lo:hi] = effective["B"]
        noise_ess[lo:hi] = effective["sigma2"]
        if lo == 0 or lo//block_rows % 12 == 11 or hi == p:
            print(f"Raw HPD and ESS complete for {hi}/{p} rows", flush=True)
    active_indices = 1 + np.flatnonzero(active_counts)
    metrics = {"n_factors_credible": int(active_indices.size), "active_factor_indices_1_based": active_indices.tolist(),
               "active_loading_entries_per_column": active_counts.tolist(),
               "credible_interval": {"level": .95, "interval": "hpd", "use_aligned": False}}
    effective = {"method": "bulk", "use_aligned": False, "n_chains": 1, "n_draws": S,
                 "B": ess_summary(loading_ess, S), "sigma2": ess_summary(noise_ess, S)}
    return metrics, effective


def covariance_metrics(B, sigma2, truth):
    mean = montecarlo_sigma_mean(B, sigma2)
    p = truth.shape[0]
    norm = float(np.linalg.norm(truth, ord="fro"))
    error = float(np.linalg.norm(mean-truth, ord="fro"))
    if not (np.isfinite(norm) and norm > 0 and np.isfinite(error)):
        raise ValueError("Invalid covariance error")
    n_nonzero = int(np.count_nonzero(np.triu(truth, 1)))
    support = {}
    for cutoff in THRESHOLDS:
        d = covariance_sparsity_metrics(mean, truth, threshold=cutoff)
        tp,fp,fn,tn = (d[k] for k in ("tp","fp","fn","tn"))
        if min(tp,fp,fn,tn)<0 or tp+fn != n_nonzero or tp+fp+fn+tn != p*(p-1)//2:
            raise ValueError("Invalid upper-triangle covariance support counts")
        for key,numerator,denom in (("fdr",fp,tp+fp),("fndr",fn,tn+fn)):
            if denom:
                if not np.isclose(d[key], numerator/denom):
                    raise ValueError("Inconsistent covariance support rate")
            elif np.isnan(d[key]):
                d[key] = None
            else:
                raise ValueError("Unexpected support rate with zero denominator")
        support[str(cutoff)] = d
    return {"covariance_posterior_mean_frobenius": error,
            "covariance_posterior_mean_relative_frobenius": error/norm,
            "covariance_support": support}


def main(demo):
    start = time.perf_counter()
    folder = STAGING / f"demo{demo}"
    metadata = json.loads((folder/"metadata.json").read_text())
    n, p, K, S = validate_metadata(metadata, demo)
    X, truth, B, sigma2 = (np.load(folder/file, mmap_mode="r", allow_pickle=False)
                            for file in ("X.npy","true_covariance.npy","B.npy","sigma2.npy"))
    if (X.shape != (n,p) or truth.shape != (p,p) or B.shape != (S,p,K)
            or sigma2.shape != (S,p) or B.dtype != np.float32 or sigma2.dtype != np.float32):
        raise ValueError("Unexpected shape/dtype of observations, truth, or saved draws")
    for key, arr in (("X",X),("covariance",truth)):
        if array_hash(arr) != metadata["data_sha256"][key]:
            raise ValueError(f"{key} on disk differs from matched run")
    metrics, effective = raw_diagnostics(B, sigma2)
    metrics.update(covariance_metrics(B,sigma2,truth))
    result = dict(metadata, metrics=metrics, ess=effective)
    result["dataset_comparison"] = dict(metadata["dataset_comparison"],
                                        baseline_X_sha256_match=metadata["dataset_comparison"]["observed_x_exact_match"])
    result["postprocessing"] = {"duration_sec": time.perf_counter()-start,
                                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output = OUTPUT/f"demo{demo}"/"gibbs.json"
    atomic_json(output, result)
    print(output.resolve(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("demo", type=int, choices=(1,2))
    main(parser.parse_args().demo)
