from datetime import datetime, timezone
from pathlib import Path
import json, platform, sys, time
import jax, jaxlib
import numpy as np
from bfm import GibbsBFM
from examples.rsr_comparison import atomic_json, array_hash
from examples.cavi_precision_comparison import _json_value

demo = int(sys.argv[1])
folder = Path(__file__).resolve().parent / f"demo{demo}"
baseline = Path("examples/results/gibbs_a4_c1_2p5_spectral_varimax_10000_burn5000_thin10")
previous = json.loads((baseline / folder.name / "gibbs.json").read_text())
opts = dict(previous["configuration"]["fit"], init_method="prior", n_iter=20000, burn_in=10000)
assert (opts["a"], opts["c1"], opts["thin"], opts["b_sigma"]) == (4.0, 2.5, 10, 1.0)
config = dict(previous["configuration"], fit=opts)
X = np.load(folder / "X.npy")
hashes = json.loads((folder/"hashes.json").read_text())
assert array_hash(X)==hashes["X"] and all(hashes[k]==previous["data_sha256"][k] for k in ("loadings","variances","covariance"))
print(f"Demo {demo} {X.shape}: fitting Gibbs, {opts}",flush=True)
started = time.perf_counter()
gs = GibbsBFM(**opts).fit(X)
wall = time.perf_counter()-started
assert gs.initialization_method_=="prior" and gs.initialization_info_["seed"]==opts["init_seed"] and gs.seed_==opts["seed"]
S = (opts["n_iter"]-opts["burn_in"])//opts["thin"]
assert S==1000 and gs.B_samples_.shape==(S,X.shape[1],opts["K"]) and gs.sigma2_samples_.shape==(S,X.shape[1])
assert gs.B_samples_.dtype==gs.sigma2_samples_.dtype==np.float32 and (gs.sigma2_samples_>0).all()
np.save(folder/"B.npy", gs.B_samples_)
np.save(folder/"sigma2.npy", gs.sigma2_samples_)
comparison = dict(historical_x_sha256=previous["data_sha256"]["X"],observed_x_sha256=hashes["X"],
                  observed_x_exact_match=previous["data_sha256"]["X"]==hashes["X"],truth_hashes_match=True,
                  dataset_generator="examples.rsr_comparison.demo_data, NumPy 2.5.5, macOS 27.2.1 Accelerate")
record = dict(configuration=config,data_sha256=hashes,dataset_comparison=comparison,generated_utc=datetime.now(timezone.utc).isoformat(),
    environment=dict(python=platform.python_version(),numpy=np.__version__,jax=jax.__version__,jaxlib=jaxlib.__version__,
                     backend=jax.default_backend(),device=str(jax.devices()[0]),platform=platform.platform()),
    fit=dict(n_draws=S,seed=gs.seed_,fit_wall_sec=wall,scan_sec=gs.runtime_sec_,gamma_mode=gs.gamma_mode_,dtype=str(gs.B_samples_.dtype),
             initialization=gs.initialization_info_))
atomic_json(folder/"metadata.json",_json_value(record))
print(f"Demo {demo}: saved {S} retained draws. Wall time {wall:.1f} s.",flush=True)
