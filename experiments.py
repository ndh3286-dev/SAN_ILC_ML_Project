"""Batch runner for the cat-state ILC experiments (paper results).

Runs many ILC loops (methods x seeds) in parallel, one JSON file per run, so a long
batch can be stopped and resumed (finished runs are skipped). Notebooks load the
results with `load_runs` and only plot.

Experiments
-----------
active_learning : how the measured settings are chosen, at a fixed budget per
    iteration (n_settings x shots):
      fisher        Bayesian D-optimal over time x phase-space point x observable
      random        uniformly random over the same candidates
      fisher_final  D-optimal, final time only
      random_final  random, final time only
    Every design always measures at least one setting at the final time.

Usage (from the repo root)
--------------------------
    python3 experiments.py active_learning --seeds 0 1 2 3 4 --workers 4
    python3 experiments.py active_learning --designs fisher random --seeds 0 --n-iter 2   # quick check
    python3 experiments.py active_learning --fitter map --out data/active_learning_map
Progress for each run is written to <out>/<run>.log (tail -f it).
"""
import argparse
import itertools
import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

DESIGNS = ("fisher", "random", "fisher_final", "random_final")

# Defaults match Qutip_Sim_Cat_State_ILC.ipynb
DEFAULTS = dict(
    nominal=dict(chi=0.150, chi_prime=0.0, kerr_cav=33e-6, kerr_qubit=220.0, n_cav=30, n_q=3),
    hardware=dict(chi=0.100, chi_prime=0.0015),         # overrides of the nominal values
    nbar=3.0, dt=0.004, t_ramp=0.040, t_pi2=0.040,
    grid_extent=3.0, grid_step=0.5, checkpoint_every=25,
    shots=1000, n_settings=16, n_iter=5,
    r_rank=8, n_plan_steps=20, anchor=1e-2,
    # naive fit: the parameters you suspect, Gaussian prior around nominal, grid-scan seed
    fit=["chi", "chi_prime"], prior_std=[0.015, 0.002],
    scan={"chi": [0.10, 0.20], "chi_prime": [-0.004, 0.004]},
    # MAP fit (--fitter map): priors on every uncertain parameter, as in the notebook
    map_priors=[("normal", "chi", dict(sigma_rel=0.10)),
                ("normal", "chi_prime", dict(sigma=0.002)),
                ("lognormal", "kerr_cav", dict(factor=3)),
                ("normal", "kerr_qubit", dict(sigma=2.0))],
    map_search=dict(n_scan=16, scan_starts=2, max_starts=2, ridge_max_dirs=1, max_nfev=60),
)


# --------------------------------------------------------------------------- #
# Problem setup (shared by every run)
# --------------------------------------------------------------------------- #
def build_problem(cfg):
    from cavity_qubit import (CavityQubitParams, CavityQubitModel, CatILC, Observables, CHANNELS,
                              nominal_cat_pulse, with_params)
    params = CavityQubitParams(**cfg["nominal"])
    model = CavityQubitModel(params)
    psi0 = model.ket(0, 0)
    ctrl = nominal_cat_pulse(model, np.sqrt(cfg["nbar"]), dt=cfg["dt"], t_ramp=cfg["t_ramp"],
                             t_pi2=cfg["t_pi2"])
    _, target = model.rollout(ctrl, psi0)
    obs = Observables.phase_space_grid(model, extent=cfg["grid_extent"], step=cfg["grid_step"], joint=True)
    cps = np.unique(np.append(np.arange(cfg["checkpoint_every"], ctrl.n_slices + 1, cfg["checkpoint_every"]),
                              ctrl.n_slices))
    ilc = CatILC(params, psi0, obs, cps, active_channels=CHANNELS)
    hw = with_params(params, list(cfg["hardware"]), list(cfg["hardware"].values()))
    return dict(params=params, model=model, psi0=psi0, ctrl=ctrl, target=target, ilc=ilc, hw=hw,
                required=[len(cps) - 1])


def make_map_fitter(cfg, prob, seed):
    from cavity_qubit import CavityQubitModel, with_params
    from map_fit import Parameter, ParameterSet, MapFitter
    params, ilc = prob["params"], prob["ilc"]
    pset = ParameterSet([getattr(Parameter, kind)(name, getattr(params, name), **kw)
                         for kind, name, kw in cfg["map_priors"]])

    def predict(theta, history):
        m = CavityQubitModel(with_params(params, pset.names, theta))
        return np.concatenate([ilc.simulate(c, model=m, settings=s)[0] for c, s, _ in history])

    return MapFitter(pset, predict, cfg["shots"], seed=seed, **cfg["map_search"])


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #
def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def run_one(job):
    """job = (out_dir, cfg, method, seed, fitter_kind). Writes <out>/<method>_seed<seed>.json and .log."""
    out_dir, cfg, method, seed, fitter_kind = job
    from cavity_qubit import run_final_state_ilc
    name = f"{method}_seed{seed}"
    path = Path(out_dir) / f"{name}.json"
    if path.exists():
        return name, "skipped (exists)"
    t0 = time.time()
    with open(Path(out_dir) / f"{name}.log", "w", buffering=1) as fh, redirect_stdout(fh):
        prob = build_problem(cfg)
        ilc = prob["ilc"]
        kw = dict(n_iter=cfg["n_iter"], r_rank=cfg["r_rank"], n_plan_steps=cfg["n_plan_steps"],
                  anchor=cfg["anchor"], n_settings=cfg["n_settings"], required_times=prob["required"],
                  shots=cfg["shots"], seed=seed, design=method)
        if fitter_kind == "map":
            fitter = make_map_fitter(cfg, prob, seed)
            ctrl_f, log = run_final_state_ilc(ilc, prob["ctrl"], prob["target"], prob["hw"], None,
                                              fitter=fitter, **kw)
        else:
            ctrl_f, log = run_final_state_ilc(ilc, prob["ctrl"], prob["target"], prob["hw"], cfg["fit"],
                                              scan=cfg["scan"], prior_std=cfg["prior_std"], **kw)
    names = log["fit_names"]
    settings = []
    for s in log["settings"]:
        t, g, k = ilc.setting_info(s)
        settings.append(dict(index=s, t=t * prob["ctrl"].dt, gamma_re=g.real, gamma_im=g.imag, kind=k))
    fits = [None if f is None else dict(z_sigma=f.z_sigma, chi2_per_dof=f.chi2_per_dof,
                                        effective_parameters=f.effective_parameters)
            for f in log.get("fits", [])]
    rec = dict(
        experiment=Path(out_dir).name, method=method, seed=seed, fitter=fitter_kind,
        fit_names=names, hardware={n: getattr(prob["hw"], n) for n in names},
        nominal={n: getattr(prob["params"], n) for n in names},
        shots_per_iter=cfg["n_settings"] * cfg["shots"],
        F_hw=log["F_hw"], F_model=log["F_model"], theta=log["theta"], theta_std=log["theta_std"],
        chi2=log["chi2"], chi2_pred=log.get("chi2_pred", []), settings=settings, fits=fits,
        final_u=ctrl_f.u, seconds=time.time() - t0)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable(rec)))
    tmp.replace(path)                                    # atomic: a stopped run leaves no partial file
    return name, f"F_hw {log['F_hw'][0]:.4f} -> {log['F_hw'][-1]:.4f} in {rec['seconds'] / 60:.1f} min"


# --------------------------------------------------------------------------- #
# Loading results (for notebooks)
# --------------------------------------------------------------------------- #
def load_runs(out_dir):
    """All finished runs in out_dir as a list of dicts (arrays as numpy)."""
    runs = []
    for p in sorted(Path(out_dir).glob("*.json")):
        if p.name == "config.json":
            continue
        r = json.loads(p.read_text())
        for k in ("F_hw", "F_model", "theta", "theta_std", "chi2", "chi2_pred", "final_u"):
            r[k] = np.array(r[k], float)
        runs.append(r)
    return runs


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["active_learning"])
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=DESIGNS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-iter", type=int, default=DEFAULTS["n_iter"])
    ap.add_argument("--shots", type=int, default=DEFAULTS["shots"])
    ap.add_argument("--n-settings", type=int, default=DEFAULTS["n_settings"])
    ap.add_argument("--fitter", choices=["naive", "map"], default="naive")
    ap.add_argument("--hw", nargs="*", default=None, metavar="NAME=VALUE",
                    help="hardware parameters (default: chi=0.140 chi_prime=0.0015)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", default=None, help="output directory (default data/<experiment>[_map])")
    a = ap.parse_args(argv)

    cfg = json.loads(json.dumps(DEFAULTS))
    cfg.update(n_iter=a.n_iter, shots=a.shots, n_settings=a.n_settings)
    if a.hw is not None:
        cfg["hardware"] = {k: float(v) for k, v in (s.split("=") for s in a.hw)}
    out = Path(a.out or f"data/{a.experiment}" + ("_map" if a.fitter == "map" else ""))
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != cfg:
        sys.exit(f"{cfg_path} holds a different configuration; use another --out (or delete it).")
    cfg_path.write_text(json.dumps(cfg, indent=1))

    jobs = [(str(out), cfg, d, s, a.fitter) for d, s in itertools.product(a.designs, a.seeds)]
    print(f"{len(jobs)} runs -> {out}/  ({a.workers} workers)", flush=True)
    t0 = time.time()
    if a.workers == 1:
        results = map(run_one, jobs)
    else:
        # one BLAS thread per worker (set before the workers import numpy)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "1"
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(a.workers)
        results = pool.imap_unordered(run_one, jobs)
    for i, (name, msg) in enumerate(results, 1):
        print(f"[{i}/{len(jobs)}  {(time.time() - t0) / 60:5.1f} min] {name}: {msg}", flush=True)
    if a.workers > 1:
        pool.close(); pool.join()


if __name__ == "__main__":
    main()
