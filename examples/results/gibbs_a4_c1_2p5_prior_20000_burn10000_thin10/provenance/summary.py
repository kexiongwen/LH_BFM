"""Compare the prior-initialized rerun to its saved spectral reference (from LH_BFM)."""
import csv
import json
import math
from pathlib import Path

from examples.rsr_comparison import write_table

BASE = Path("examples/results/gibbs_a4_c1_2p5_spectral_varimax_10000_burn5000_thin10")
OUT = Path("examples/results/gibbs_a4_c1_2p5_prior_20000_burn10000_thin10")


def summarize(record):
    cfg, fit, m, ess = (record[k] for k in ("configuration", "fit", "metrics", "ess"))
    opts = cfg["fit"]
    draws = (opts["n_iter"] - opts["burn_in"]) // opts["thin"]
    p, K = cfg["shape"][1], opts["K"]
    assert cfg["method"] == "gibbs" and fit["seed"] == opts["seed"]
    assert fit["dtype"] == "float32" and fit["gamma_mode"] == "exact"
    assert fit["initialization"]["method"] == opts["init_method"] and fit["initialization"]["seed"] == opts["init_seed"]
    assert m["credible_interval"] == {"level": .95, "interval": "hpd", "use_aligned": False}
    assert draws == fit["n_draws"] == ess["n_draws"] and ess["n_chains"] == 1
    assert ess["method"] == "bulk" and not ess["use_aligned"]
    active = m["active_loading_entries_per_column"]
    assert len(active) == K and all(0 <= x <= p for x in active)
    assert m["active_factor_indices_1_based"] == [j for j, a in enumerate(active, 1) if a > 0]
    assert m["n_factors_credible"] == len(m["active_factor_indices_1_based"])
    row = dict(
        demo=cfg["demo"], a=opts["a"], c1=opts["c1"], c2=opts["c2"],
        a_sigma=opts["a_sigma"], b_sigma=opts["b_sigma"], K=K, center=opts["center"],
        initialization=opts["init_method"], init_seed=opts["init_seed"],
        data_seed=cfg["data_seed"], sampler_seed=opts["seed"], sweeps=opts["n_iter"],
        burn_in=opts["burn_in"], thin=opts["thin"], kept_draws=draws,
        fit_wall_sec=fit["fit_wall_sec"], scan_sec=fit["scan_sec"], true_rank=cfg["true_rank"],
        factors_raw_hpd_95=m["n_factors_credible"],
        covariance_frobenius=m["covariance_posterior_mean_frobenius"],
        covariance_relative_frobenius=m["covariance_posterior_mean_relative_frobenius"],
    )
    assert all(math.isfinite(row[key]) and row[key] >= 0
               for key in ("covariance_frobenius", "covariance_relative_frobenius"))
    for cutoff in ("0.0001", "0.01"):
        counts = m["covariance_support"][cutoff]
        tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
        assert min(tp, fp, fn, tn) >= 0 and tp + fp + fn + tn == p*(p-1)//2
        for key, numer, denom in (("fdr", fp, fp+tp), ("fndr", fn, fn+tn)):
            if denom:
                assert math.isclose(counts[key], numer / denom)
            else:
                assert counts[key] is None
            row[f"{key}_at_{cutoff}"] = counts[key]
    for group, entries in (("B", p*K), ("sigma2", p)):
        stats = ess[group]
        assert stats["n_draws"] == draws and stats["n_entries"] == entries
        assert 0 < stats["min"] <= stats["median"] <= stats["max"] < math.inf
        for key in ("min", "median"):
            row[f"{group}_bulk_ess_{key}"] = stats[key]
    return row


def validate_pair(old, new, demo):
    cfg, opts = old["configuration"], old["configuration"]["fit"]
    assert cfg["demo"] == demo and cfg["shape"] == [100, {1: 1956, 2: 1000}[demo]] and cfg["true_rank"] == 5
    assert opts["a"] == 4 and opts["c1"] == 2.5 and opts["K"] == 50
    assert (opts["init_method"], opts["n_iter"], opts["burn_in"], opts["thin"]) == ("spectral_varimax", 10000, 5000, 10)
    expected_opts = dict(opts, init_method="prior", n_iter=20000, burn_in=10000)
    assert new["configuration"] == dict(cfg, fit=expected_opts)
    previous_hashes = old["data_sha256"]
    current_hashes = new["data_sha256"]
    assert set(previous_hashes) == set(current_hashes) == {"X", "covariance", "variances", "loadings"}
    for key in ("covariance", "variances", "loadings"):
        assert current_hashes[key] == previous_hashes[key]
    comparison = new["dataset_comparison"]
    assert comparison["historical_x_sha256"] == previous_hashes["X"]
    assert comparison["observed_x_sha256"] == current_hashes["X"]
    assert comparison["observed_x_exact_match"] is (previous_hashes["X"] == current_hashes["X"])
    assert comparison["truth_hashes_match"] is True and comparison["dataset_generator"]
    for key in ("backend", "jax", "jaxlib", "numpy"):
        assert old["environment"][key] == new["environment"][key]
    for cutoff in ("0.0001", "0.01"):
        base_counts = old["metrics"]["covariance_support"][cutoff]
        new_counts = new["metrics"]["covariance_support"][cutoff]
        assert base_counts["tp"] + base_counts["fn"] == new_counts["tp"] + new_counts["fn"]


def main():
    summaries, comparison = [], []
    with (BASE / "summary.csv").open(newline="") as handle:
        baseline_csv = list(csv.DictReader(handle))
    for demo in (1, 2):
        name = Path(f"demo{demo}") / "gibbs.json"
        old, new = (json.loads((d / name).read_text()) for d in (BASE, OUT))
        validate_pair(old, new, demo)
        prev_row = summarize(old)
        assert baseline_csv[demo-1] == {k: str(v) for k, v in prev_row.items()}
        current_row = summarize(new)
        summaries.append(current_row)
        for directory, record, row in ((BASE, old, prev_row), (OUT, new, current_row)):
            S = row["kept_draws"]
            comparison.append(dict(
                **row, first_kept_sweep=row["burn_in"] + row["thin"],
                last_kept_sweep=row["burn_in"] + S * row["thin"],
                B_bulk_ess_min_per_kept_draw=row["B_bulk_ess_min"] / S,
                B_bulk_ess_median_per_kept_draw=row["B_bulk_ess_median"] / S,
                data_X_sha256=record["data_sha256"]["X"],
                historical_X_match=record["data_sha256"]["X"] == old["data_sha256"]["X"],
                source=str(directory / name),
            ))
    write_table(OUT / "summary.csv", summaries)
    write_table(OUT / "comparison.csv", comparison)
    print(OUT / "summary.csv", OUT / "comparison.csv", sep="\n")


if __name__ == "__main__":
    main()
