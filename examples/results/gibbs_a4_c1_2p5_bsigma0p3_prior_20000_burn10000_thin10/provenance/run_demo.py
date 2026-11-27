"""Run from the project root with PYTHONPATH=.: python run_demo.py {1,2} DRAW_DIRECTORY [--metrics-only]."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import runpy
import time

import jax
import jaxlib
import numpy as np

from bfm import GibbsBFM
from examples.rsr_comparison import array_hash, atomic_json

OUTPUT = Path(__file__).resolve().parents[1]
BASELINE = OUTPUT.parent / "gibbs_a4_c1_2p5_prior_20000_burn10000_thin10"


def run(demo, draw_directory, metrics_only):
    directory = OUTPUT / f"demo{demo}"
    reference = BASELINE / directory.name
    scratch = draw_directory / directory.name
    scratch.mkdir(parents=True, exist_ok=True)
    old = json.loads((reference / "gibbs.json").read_text())
    original_opts = old["configuration"]["fit"]
    assert original_opts["b_sigma"] == 1 and old["configuration"]["method"] == "gibbs"
    opts = dict(original_opts, b_sigma=0.3)
    assert (opts["a"], opts["c1"], opts["init_method"], opts["n_iter"], opts["burn_in"], opts["thin"]) == (4, 2.5, "prior", 20000, 10000, 10)
    config = dict(old["configuration"], fit=opts)
    X = np.load(directory / "X.npy")
    with np.load(directory / "truth.npz") as archive:
        truth = archive["covariance"]
    hashes = old["data_sha256"]
    assert array_hash(X) == array_hash(np.load(reference / "X.npy")) == hashes["X"]
    assert array_hash(truth) == hashes["covariance"]
    metadata_path = scratch / "metadata.json"
    if not metrics_only:
        print(f"{directory.name} | {X.shape} | {opts}", flush=True)
        start = time.perf_counter()
        model = GibbsBFM(**opts).fit(X)
        elapsed = time.perf_counter() - start
        S = (opts["n_iter"] - opts["burn_in"]) // opts["thin"]
        assert model.b_sigma == 0.3 and model.initialization_method_ == "prior"
        assert model.seed_ == opts["seed"] and model.initialization_info_["seed"] == opts["init_seed"]
        assert model.B_samples_.shape == (S, X.shape[1], opts["K"])
        assert model.sigma2_samples_.shape == (S, X.shape[1]) and S == 1000
        assert model.B_samples_.dtype == model.sigma2_samples_.dtype == np.float32
        np.save(scratch / "B.npy", model.B_samples_)
        np.save(scratch / "sigma2.npy", model.sigma2_samples_)
        record = dict(
            configuration=config, data_sha256=hashes,
            dataset_comparison=dict(baseline=str(reference), historical_x_sha256=hashes["X"],
                                    observed_x_sha256=array_hash(X), observed_x_exact_match=True,
                                    truth_hashes_match=True, dataset_source="archived X and truth of b_sigma=1 run"),
            generated_utc=datetime.now(timezone.utc).isoformat(),
            environment=dict(python=platform.python_version(), numpy=np.__version__, jax=jax.__version__,
                             jaxlib=jaxlib.__version__, backend=jax.default_backend(), device=str(jax.devices()[0]),
                             platform=platform.platform()),
            fit=dict(n_draws=S, seed=int(model.seed_), fit_wall_sec=elapsed, scan_sec=float(model.runtime_sec_),
                     gamma_mode=model.gamma_mode_, dtype=str(model.B_samples_.dtype),
                     initialization=model.initialization_info_),
        )
        atomic_json(metadata_path, record)
        print(f"{directory.name} saved {S} draws after {elapsed:.1f} seconds", flush=True)
        del model
    record = json.loads(metadata_path.read_text())
    assert record["configuration"] == config and record["data_sha256"] == hashes
    assert record["fit"]["initialization"]["method"] == "prior" and record["fit"]["gamma_mode"] == "exact"
    start = time.perf_counter()
    metrics_file = BASELINE / "provenance" / "metrics.py"
    post = runpy.run_path(str(metrics_file))
    B = np.load(scratch / "B.npy", mmap_mode="r")
    sigma2 = np.load(scratch / "sigma2.npy", mmap_mode="r")
    metrics, effective = post["raw_diagnostics"](B, sigma2)
    metrics.update(post["covariance_metrics"](B, sigma2, truth))
    record.update(metrics=metrics, ess=effective,
                  postprocessing=dict(source=str(metrics_file), duration_sec=time.perf_counter()-start))
    atomic_json(directory / "gibbs.json", record)
    print(directory / "gibbs.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("demo", type=int, choices=(1, 2))
    parser.add_argument("draw_directory", type=Path)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    run(args.demo, args.draw_directory, args.metrics_only)
