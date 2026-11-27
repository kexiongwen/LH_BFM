import json
from pathlib import Path
import numpy as np
from examples.rsr_comparison import demo_data, array_hash, atomic_json

root = Path(__file__).resolve().parent
baseline = Path("examples/results/gibbs_a4_c1_2p5_spectral_varimax_10000_burn5000_thin10")
for demo in (1, 2):
    folder = root / f"demo{demo}"
    folder.mkdir(exist_ok=True)
    data = demo_data(demo)
    hashes = dict(zip(("X","loadings","variances","covariance"), map(array_hash,data)))
    previous = json.loads((baseline / folder.name / "gibbs.json").read_text())
    if any(previous["data_sha256"][key] != hashes[key] for key in ("loadings", "variances", "covariance")):
        raise ValueError(f"Dataset mismatch on demo {demo}")
    np.save(folder / "X.npy", data[0])
    np.save(folder / "true_covariance.npy", data[3])
    atomic_json(folder / "hashes.json", hashes)
    archive = Path("examples/results/gibbs_a4_c1_2p5_prior_20000_burn10000_thin10") / folder.name
    archive.mkdir(parents=True, exist_ok=True)
    np.save(archive / "X.npy", data[0])
    assert array_hash(np.load(archive/"X.npy")) == hashes["X"]
    print(f"Demo {demo}: verified simulation truth and archived observations X={hashes['X']}", flush=True)
