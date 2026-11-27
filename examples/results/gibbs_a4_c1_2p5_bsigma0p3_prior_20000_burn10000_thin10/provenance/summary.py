"""Summarize the two matched Gibbs experiments from their saved JSON records."""
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from examples.rsr_comparison import array_hash, write_table


BASE = Path("examples/results/gibbs_a4_c1_2p5_prior_20000_burn10000_thin10")
OUT = Path("examples/results/gibbs_a4_c1_2p5_bsigma0p3_prior_20000_burn10000_thin10")
summarize = runpy.run_path(str(BASE / "provenance" / "summary.py"))["summarize"]


def validate_pair(demo, previous, current):
    cfg = previous["configuration"]
    opts = cfg["fit"]
    assert cfg["demo"] == demo and cfg["shape"] == [100, {1: 1956, 2: 1000}[demo]]
    assert cfg["true_rank"] == 5 and cfg["data_seed"] == 10 + demo
    assert cfg["method"] == "gibbs"
    assert (opts["a"], opts["c1"], opts["c2"], opts["K"]) == (4, 2.5, 1, 50)
    assert (opts["a_sigma"], opts["b_sigma"], opts["init_method"]) == (1, 1, "prior")
    assert (opts["n_iter"], opts["burn_in"], opts["thin"]) == (20000, 10000, 10)
    assert opts["init_seed"] == opts["seed"] == 2026
    assert current["configuration"] == dict(cfg, fit=dict(opts, b_sigma=0.3))
    assert current["fit"]["initialization"] == previous["fit"]["initialization"]
    digests = current["data_sha256"]
    assert digests == previous["data_sha256"]
    assert set(digests) == {"X", "loadings", "variances", "covariance"}
    for folder in (BASE, OUT):
        x = np.load(folder / f"demo{demo}" / "X.npy", mmap_mode="r", allow_pickle=False)
        assert list(x.shape) == cfg["shape"] and array_hash(x) == digests["X"]
    with np.load(OUT / f"demo{demo}" / "truth.npz", allow_pickle=False) as truth:
        assert array_hash(truth["covariance"]) == digests["covariance"]
    assert current["dataset_comparison"]["observed_x_exact_match"] is True
    assert current["dataset_comparison"]["truth_hashes_match"] is True
    for key in ("numpy", "jax", "jaxlib", "backend"):
        assert current["environment"][key] == previous["environment"][key]
    for cutoff in ("0.0001", "0.01"):
        left = previous["metrics"]["covariance_support"][cutoff]
        right = current["metrics"]["covariance_support"][cutoff]
        assert left["tp"] + left["fn"] == right["tp"] + right["fn"]


def read_table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def csv_row(row):
    return {key: "" if value is None else str(value) for key, value in row.items()}


def main():
    history = read_table(BASE / "summary.csv")
    assert len(history) == 2
    comparator = []
    new_rows = []
    for demo in (1, 2):
        name = Path(f"demo{demo}") / "gibbs.json"
        previous, current = (json.loads((d / name).read_text()) for d in (BASE, OUT))
        validate_pair(demo, previous, current)
        old_row, new_row = (summarize(record) for record in (previous, current))
        assert csv_row(old_row) == history[demo - 1]
        new_rows.append(new_row)
        for row, folder in ((old_row, BASE), (new_row, OUT)):
            comparator.append(dict(
                **row,
                first_kept_sweep=row["burn_in"] + row["thin"],
                last_kept_sweep=row["burn_in"] + row["thin"] * row["kept_draws"],
                data_X_sha256=previous["data_sha256"]["X"],
                source=str(folder / name),
            ))
    for name, rows in (("summary.csv", new_rows), ("comparison.csv", comparator)):
        write_table(OUT / name, rows)
        assert read_table(OUT / name) == [csv_row(row) for row in rows]


if __name__ == "__main__":
    main()
