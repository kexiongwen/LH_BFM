"""Rotation–scale–rotation variational inference under the LH loading prior."""
from .cavi import CaviBFM
from ._vi._rsr_runner import RsrOptions


class RsrBFM(CaviBFM):
    """Run a safeguarded parameter-expansion step after each CAVI sweep.

    Data, precision and fitted summaries follow CaviBFM. The default
    initialization is standard_normal; pass init_method to select a spectral start.
    An expansion transforms both Gaussian means and covariances, refreshes
    the LH shrinkage and noise factors, and compares the actual fitted ELBO
    with the same sweep's ordinary CAVI state. A rejected proposal keeps
    that CAVI state. The absolute stopping tolerance applies to the total
    gain of the completed sweep.

    rotation_tol and scale_tol default to 1e-3 and 1e-4 in float32, or
    1e-8 and 1e-6 in float64. rotation_max_sweeps bounds each rotation
    phase, polish_steps counts additional MM steps per pair, and
    scale_max_iter bounds each scalar scale solve.

    rsr_diagnostics_ contains arrays indexed by completed sweep: cavi_gain,
    rsr_gain, accepted, accepted_pairs (within the proposal), scale_certified
    (one boolean per column), rotation_gap and bound_valid. The gap refers
    to rotation at the retained state. NaN marks an unresolved spectral bound.
    """
    def __init__(
        self, K, a=4.0, c1=2.5, c2=1.0, a_sigma=1.0, b_sigma=1.0,
        center=True, tol=1e-1, max_iter=1000, *, initial_state=None,
        jit=True, chunk_size=50, graph=False, audit_every=50, drop_budget=0.5,
        verbose=False, init_method="standard_normal", init_seed=2026,
        precision="float32", rotation_tol=None, scale_tol=None,
        rotation_max_sweeps=5, polish_steps=3, scale_max_iter=50,
    ):
        super().__init__(
            K=K, a=a, c1=c1, c2=c2, a_sigma=a_sigma, b_sigma=b_sigma,
            center=center, tol=tol, max_iter=max_iter, initial_state=initial_state,
            jit=jit, chunk_size=chunk_size, graph=graph, audit_every=audit_every,
            drop_budget=drop_budget, verbose=verbose, init_method=init_method,
            init_seed=init_seed, precision=precision,
        )
        self.rotation_tol = rotation_tol
        self.scale_tol = scale_tol
        self.rotation_max_sweeps = rotation_max_sweeps
        self.polish_steps = polish_steps
        self.scale_max_iter = scale_max_iter

    def _driver_options(self, dtype):
        options = RsrOptions.resolve(
            dtype, self.rotation_tol, self.scale_tol, self.rotation_max_sweeps,
            self.polish_steps, self.scale_max_iter)
        return {"_rsr_options": options}

    def _fit_arrays(self, Xc):
        super()._fit_arrays(Xc)
        self.rsr_diagnostics_ = self.raw_output_["rsr_diagnostics"]
