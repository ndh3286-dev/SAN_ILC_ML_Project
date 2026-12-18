"""Batch runner for the two-qubit SWAP experiments (paper results).

Same set-up as Qutip_Sim_Final_Unitary_RL.ipynb (offline crosstalk 0.05 pH, hardware
0.55 pH, rank 8, 4 measurement times x 2 input states x 6 Paulis x 1000 shots per
iteration). One .npz file per run; finished runs are skipped, so a batch can be
stopped and resumed. The RL results are not rerun: they are in data/rl_vs_ilc.npz.

Methods
-------
Two "two-step" methods (identify the model, then re-optimize on it; nothing from the
measured error enters the pulse directly):
  fit-replan      fit the two crosstalk terms M[1,0], M[0,1] (Gauss-Newton, grid-scan seed),
                  re-plan the pulse on the fitted model (ilc.run_final_unitary_ilc)
  map-fit-replan  same, with a MAP fit of 11 parameters with physical priors (map_fit.MapFitter)
Two ILC methods (one step per pulse, driven by the measured error e = y_meas - y_target,
learning matrix from the truncated SVD of a model's trajectory Jacobian):
  ilc-nominal     Jacobian of the nominal model; nothing is fitted (ilc.run_nominal_ilc;
                  qilc's svd_nominal; the ILC of standard robotics courses)
  ilc-fitted      Jacobian of the model fitted as in fit-replan (ilc.run_fitted_ilc; qilc's svd_fitted)
Both ILC methods start from the nominal pulse and track the nominal trajectory at every
measured time (config "ilc_track": "trajectory"; "final" = final-time rows only). The
re-plan methods optimize the final-map fidelity offline on the fitted model.
Old run files named ilc_*, map_*, nofit_* are read as fit-replan, map-fit-replan and
ilc-nominal, and count as finished runs of those methods.

Hardware errors (--errors)
--------------------------
  none                  the 0.55 pH crosstalk only
  NAME=VALUE            an extra error on top, e.g. J=0.008 or q2.flux_offset=0.02
  hidden                the eight hidden errors of the RL notebook (J and flux offsets: inside
                        map-fit-replan's 11 parameters, outside fit-replan's 2)
  unmodeled             errors outside every fitted parameter set: flux-line low-pass filter
                        (flux_lowpass=TAU ns) and qubit-drive amplitude (drive_scale=S)

Usage (from the repo root)
--------------------------
    python3 experiments_swap.py runs --seeds 0 1 2 3 4              # all four methods
    python3 experiments_swap.py runs --methods fit-replan map-fit-replan ilc-fitted --errors hidden --seeds 0 1 2
    python3 experiments_swap.py runs --methods ilc-fitted ilc-nominal --n-iter 20 --ilc-gain 0.3 --ilc-track final --out data/swap_ilc
    python3 experiments_swap.py runs --methods ilc-fitted --errors flux_lowpass=0.5 --seeds 0 --n-iter 50 --ilc-gain 0.3 --ilc-track final --rescan-until 3 --fit-until 5 --out data/swap_ilc_unmod
    python3 experiments_swap.py landscape --run data/swap/fit-replan_none_seed0.npz
Progress for each run is written to <out>/<run>.log.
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

METHODS = ("fit-replan", "map-fit-replan", "ilc-nominal", "ilc-fitted")
LEGACY = {"ilc": "fit-replan", "map": "map-fit-replan", "nofit": "ilc-nominal"}   # old method keys
OLD_NAME = {v: k for k, v in LEGACY.items()}
HIDDEN = ["J=0.008", "J=0.009", "J=0.011", "J=0.012", "q1.flux_offset=-0.01", "q1.flux_offset=0.01",
          "q2.flux_offset=-0.02", "q2.flux_offset=0.02"]

DEFAULTS = dict(
    nominal=dict(q1=dict(f_max=6.0, alpha=-0.20), q2=dict(f_max=5.6, alpha=-0.21), J=0.010,
                 M=[[2.00, 0.05], [0.05, 2.00]], I_idle=[0.0, 0.0], n_levels=3),
    hardware_M=[[2.00, 0.55], [0.55, 2.00]],
    dt=0.02, t_edge=5.0, t_pi=20.0, checkpoint_every=25,
    shots=1000, n_times=4, substeps=4, n_iter=6,
    r_rank=8, n_plan_steps=20, anchor=1e-2,
    fit=["M[1,0]", "M[0,1]"], prior_std=[1.0, 1.0], scan_lo_hi=[-1.0, 1.5],   # scan = nominal + (lo, hi)
    map_priors=[("M[0,0]", dict(sigma_rel=0.05)), ("M[1,1]", dict(sigma_rel=0.05)),
                ("M[0,1]", dict(sigma=0.5)), ("M[1,0]", dict(sigma=0.5)), ("J", dict(sigma_rel=0.05)),
                ("q1.f_max", dict(sigma=0.005)), ("q2.f_max", dict(sigma=0.005)),
                ("q1.alpha", dict(sigma=0.005)), ("q2.alpha", dict(sigma=0.005)),
                ("q1.flux_offset", dict(sigma=0.005)), ("q2.flux_offset", dict(sigma=0.005))],
    map_search=dict(n_scan=256, scan_starts=5, max_starts=5, max_nfev=300),
    ilc_gain=1.0,                                     # ILC step gain (ilc-nominal, ilc-fitted)
    ilc_track="trajectory",                           # ILC steps track the nominal trajectory at the measured times
    rescan_until=None,                                # rerun the global fit search when chi2/meas > 3, on iterations < this (None: always)
    fit_until=None,                                   # refit only on iterations < fit_until (None: every iteration)
    probe="basic",                                    # measurements: see PROBES
)

# Measurement sets (input states x observables, each at n_times times)
#   basic: |00>, |++>; the 6 single-qubit Paulis                          (2 x 6  = 12 settings per time)
#   full : |00>, |01>, |10>, |11>, |++>; 6 single-qubit Paulis + 9 two-qubit
#          correlators P1 (x) P2. |++> stays: computational inputs alone cannot
#          see the gate's phases                                          (5 x 15 = 75 settings per time)
PROBES = {"basic": dict(states=[("0", "0"), ("+", "+")], correlators=False),
          "full": dict(states=[("0", "0"), ("0", "1"), ("1", "0"), ("1", "1"), ("+", "+")], correlators=True)}


# --------------------------------------------------------------------------- #
# Problem setup (as in the RL notebook)
# --------------------------------------------------------------------------- #
def _system(d, M=None):
    from two_qubit_model import QubitParams, SystemParams
    return SystemParams(q1=QubitParams(**d["q1"]), q2=QubitParams(**d["q2"]), J=d["J"],
                        M=d["M"] if M is None else M, I_idle=d["I_idle"], n_levels=d["n_levels"])


def build_problem(cfg, error=None):
    from two_qubit_model import Controls, TwoQubitModel
    from ilc import SVDILC, embedded_paulis, embedded_correlators, product_state, with_parameters
    params = _system(cfg["nominal"])
    model = TwoQubitModel(params)
    real_params = _system(cfg["nominal"], M=cfg["hardware_M"])
    if error and error[0] in ("flux_lowpass", "drive_scale"):
        hw = distorted_model(real_params, *error)
    else:
        hw = (with_parameters(real_params, [error[0]], [error[1]]) if error else TwoQubitModel(real_params))

    dt, t_edge, t_pi = cfg["dt"], cfg["t_edge"], cfg["t_pi"]
    t_swap = 1 / (4 * params.J) - t_edge / 4.0
    N = round(t_pi / dt) + round(t_edge / dt) + round(t_swap / dt)
    ctrl = Controls.idle(model, N, dt)
    N_pi = round(t_pi / dt)
    t = ctrl.t_mid[:N_pi]
    g = np.exp(-0.5 * ((t - t_pi / 2) / (t_pi / 5)) ** 2)
    ctrl.ux[0, :N_pi] = 0.5 * g / (g.sum() * dt)
    I_res = model.currents_for_frequencies([model.f_idle[1], model.f_idle[1]])
    sigma = t_edge / 3
    t_on, t_off = t_pi + t_edge, t_pi + t_edge + t_swap
    tm = ctrl.t_mid
    g0 = np.exp(-0.5 * (t_edge / sigma) ** 2)
    edge = lambda x: np.clip((np.exp(-0.5 * (x / sigma) ** 2) - g0) / (1 - g0), 0, 1)
    env = np.where(tm < t_pi, 0.0, np.where(tm < t_on, edge(tm - t_on),
                   np.where(tm <= t_off, 1.0, edge(tm - t_off))))
    ctrl.I[:] = model.p.I_idle[:, None] + env[None, :] * (I_res - model.p.I_idle)[:, None]

    probe = PROBES[cfg.get("probe", "basic")]
    paulis = embedded_paulis(model)
    if probe["correlators"]:
        paulis.update(embedded_correlators(model))
    states = [product_state(model, a, b) for a, b in probe["states"]]
    cps = np.unique(np.append(np.arange(cfg["checkpoint_every"], N + 1, cfg["checkpoint_every"]), N))
    ilc = SVDILC(model, states, list(paulis.values()), cps)
    _, U_target = ilc.simulate_rollout(ctrl)
    return dict(params=params, model=model, real_params=real_params, hw=hw, ctrl=ctrl, ilc=ilc,
                U_target=U_target, required=[len(cps) - 1],
                shots_per_iter=cfg["n_times"] * len(states) * len(paulis) * cfg["shots"])


# Errors outside every parameter set fitted here ("unmodeled"): applied to the controls the
# hardware receives, inside every hardware rollout. (A drive scale could be modeled, as qilc
# does, but none of the fits here includes one.)
#   flux_lowpass=TAU   first-order low-pass on both flux lines (I1, I2), time constant TAU [ns]
#   drive_scale=S      both qubit drives (ux, uy) scaled by S
UNMODELED = ["flux_lowpass=0.1", "flux_lowpass=0.2", "flux_lowpass=0.5", "drive_scale=0.9", "drive_scale=0.8"]


def distorted_model(params, kind, value):
    """TwoQubitModel whose rollouts see distorted controls (see UNMODELED)."""
    from two_qubit_model import Controls, TwoQubitModel

    class DistortedModel(TwoQubitModel):
        def distort(self, ctrl):
            if kind == "flux_lowpass":
                a = 1 - np.exp(-ctrl.dt / value)           # exact for piecewise-constant input
                I = np.empty_like(ctrl.I)
                y = ctrl.I[:, 0].copy()                      # line settled at the first value
                for k in range(ctrl.I.shape[1]):
                    y = y + a * (ctrl.I[:, k] - y)
                    I[:, k] = y
                return Controls(ctrl.dt, I, ctrl.ux, ctrl.uy)
            if kind == "drive_scale":
                return Controls(ctrl.dt, ctrl.I, value * ctrl.ux, value * ctrl.uy)
            raise ValueError(f"unknown unmodeled error {kind!r}")

        def slice_hamiltonians(self, ctrl):
            return super().slice_hamiltonians(self.distort(ctrl))

    return DistortedModel(params)


def parse_error(s):
    if s in (None, "none"):
        return None
    name, v = s.split("=")
    return name, float(v)


def error_tag(s):
    return "none" if s in (None, "none") else s.replace("=", "_")


def make_map_fitter(cfg, prob, seed):
    from map_fit import Parameter, ParameterSet, MapFitter
    from ilc import get_param, with_parameters
    params, ilc = prob["params"], prob["ilc"]
    pset = ParameterSet([Parameter.normal(n, get_param(params, n), **kw) for n, kw in cfg["map_priors"]])

    def predict(theta, history):
        m = with_parameters(params, pset.names, theta)
        return np.concatenate([ilc.simulate_rollout(c, model=m, times=t)[0] for c, t, _ in history])

    return MapFitter(pset, predict, cfg["shots"], seed=seed, **cfg["map_search"])   # rescans set per iteration


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #
def run_one(job):
    out_dir, cfg, method, err, seed = job
    from ilc import get_param, run_final_unitary_ilc, run_nominal_ilc, run_fitted_ilc, ctrl_to_array
    name = f"{method}_{error_tag(err)}_seed{seed}"
    path = Path(out_dir) / f"{name}.npz"
    if path.exists():
        return name, "skipped (exists)"
    if method in OLD_NAME:
        old = Path(out_dir) / f"{OLD_NAME[method]}_{error_tag(err)}_seed{seed}.npz"
        if old.exists():
            return name, f"skipped (exists as {old.name})"
    t0 = time.time()
    error = parse_error(err)
    with open(Path(out_dir) / f"{name}.log", "w", buffering=1) as fh, redirect_stdout(fh):
        prob = build_problem(cfg, error)
        ilc, ctrl, params = prob["ilc"], prob["ctrl"], prob["params"]
        common = dict(n_iter=cfg["n_iter"], n_times=cfg["n_times"], required_times=prob["required"],
                      shots=cfg["shots"], substeps=cfg["substeps"], seed=seed, r_rank=cfg["r_rank"])
        fit_opts = dict(chi2_rescan=3.0, rescan_until=cfg["rescan_until"], fit_until=cfg["fit_until"])
        scan = {n: (get_param(params, n) + cfg["scan_lo_hi"][0], get_param(params, n) + cfg["scan_lo_hi"][1])
                for n in cfg["fit"]}
        if method == "ilc-nominal":
            ctrl_f, log = run_nominal_ilc(ilc, ctrl, prob["U_target"], prob["hw"], gain=cfg["ilc_gain"],
                                          track=cfg["ilc_track"], **common)
        elif method == "ilc-fitted":
            ctrl_f, log = run_fitted_ilc(ilc, ctrl, prob["U_target"], params, prob["hw"], cfg["fit"], scan=scan,
                                         prior_std=cfg["prior_std"], gain=cfg["ilc_gain"],
                                         track=cfg["ilc_track"], **fit_opts, **common)
        else:
            fitter = make_map_fitter(cfg, prob, seed) if method == "map-fit-replan" else None
            ctrl_f, log = run_final_unitary_ilc(
                ilc, ctrl, prob["U_target"], params, prob["hw"], cfg["fit"], scan=scan,
                prior_std=cfg["prior_std"], n_plan_steps=cfg["n_plan_steps"], anchor=cfg["anchor"],
                warm_start=False, fitter=fitter, **fit_opts, **common)

    names = list(log["fit_names"])
    real = prob["real_params"]
    if error:
        from ilc import set_param
        set_param(real, error[0], error[1])
    rec = dict(
        F_hw=np.array(log["F_hw"]),
        theta=np.array(log["theta"], float).reshape(len(log["F_hw"]), -1),
        theta_std=np.array(log.get("theta_std", []), float).reshape(-1, len(names)) if names else np.zeros((0, 0)),
        chi2=np.array(log.get("chi2", []), float), chi2_pred=np.array(log.get("chi2_pred", []), float),
        pulses=np.array([m[0] for m in log["measured"]]),
        positions=np.array([m[1] for m in log["measured"]]),
        y_meas=np.array([m[2] for m in log["measured"]]),
        final_pulse=ctrl_to_array(ctrl_f), nominal_pulse=ctrl_to_array(ctrl),
        checkpoints=ilc.checkpoints, dt=ctrl.dt,
        fit_names=np.array(names), hardware_theta=np.array([get_param(real, n) for n in names]),
        nominal_theta=np.array([get_param(params, n) for n in names]),
    )
    fits = [f for f in log.get("fits", []) if f is not None]
    if fits:                                              # MAP: posterior per iteration
        rec["cov_theta"] = np.array([f.cov_z * np.outer(*(2 * [f.theta_sigma / f.z_sigma])) for f in fits])
        rec["z_sigma"] = np.array([f.z_sigma for f in fits])
        rec["chi2_per_dof"] = np.array([f.chi2_per_dof for f in fits])
        rec["effective_parameters"] = np.array([f.effective_parameters for f in fits])
    meta = dict(method=method, error=err or "none", seed=seed, shots_per_iter=prob["shots_per_iter"],
                seconds=time.time() - t0, config=cfg)
    rec["meta"] = np.array(json.dumps(meta))
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **rec)
    tmp.replace(path)                                     # atomic: a stopped run leaves no partial file
    return name, f"F_hw {log['F_hw'][0]:.4f} -> {log['F_hw'][-1]:.4f} in {meta['seconds'] / 60:.1f} min"


def load_runs(out_dir="data/swap"):
    """Finished runs as a list of dicts (meta fields merged in)."""
    if not Path(out_dir).is_dir():
        raise FileNotFoundError(f"no results folder {out_dir!r}; run `experiments_swap.py runs --out {out_dir}` first")
    runs = []
    for p in sorted(Path(out_dir).glob("*_seed*.npz")):
        if ".tmp" in p.name or p.name.startswith("landscape_"):
            continue
        with np.load(p) as z:
            r = {k: z[k] for k in z.files}
        r.update(json.loads(str(r.pop("meta"))))
        r["method"] = LEGACY.get(r["method"], r["method"])
        r["fit_names"] = [str(n) for n in r["fit_names"]]
        runs.append(r)
    return runs


# --------------------------------------------------------------------------- #
# Error landscape of the two-parameter crosstalk fit
# --------------------------------------------------------------------------- #
def _landscape_row(args):
    cfg, names, m_row, m_col, history, shots = args
    from ilc import with_parameters, array_to_ctrl
    prob = build_problem(cfg)
    ilc, params = prob["ilc"], prob["params"]
    y = np.concatenate([h[2] for h in history])
    w = shots / np.maximum(1 - y ** 2, 1 / shots)
    ctrls = [array_to_ctrl(a, cfg["dt"]) for a, _, _ in history]
    out = np.empty(len(m_col))
    for j, v in enumerate(m_col):
        m = with_parameters(params, names, [m_row, v])
        yp = np.concatenate([ilc.simulate_rollout(c, model=m, times=t)[0] for c, (_, t, _) in zip(ctrls, history)])
        out[j] = np.mean(w * (y - yp) ** 2)
    return out


def landscape(run_path, iters=(1, 2), grid=121, lo=-1.5, hi=1.5, workers=4, out=None):
    """chi^2/meas of the data measured up to iteration k, over the (fit[0], fit[1]) plane,
    with the other parameters at their nominal values (the naive fit's model).
    Uses the pulses and measurements saved in a run file (any method)."""
    run = np.load(run_path)
    meta = json.loads(str(run["meta"]))
    cfg = meta["config"]
    names = cfg["fit"]
    axis = np.linspace(lo, hi, grid)
    res = dict(axis=axis, names=np.array(names), iters=np.array(iters), run=np.array(str(run_path)))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers) as pool:
        for k in iters:
            history = [(run["pulses"][i], run["positions"][i], run["y_meas"][i]) for i in range(k)]
            t0 = time.time()
            rows = pool.map(_landscape_row, [(cfg, names, a, axis, history, cfg["shots"]) for a in axis])
            res[f"chi2_iter{k}"] = np.array(rows)          # [i, j] = (names[0] = axis[i], names[1] = axis[j])
            print(f"iteration {k}: {grid}x{grid} grid in {(time.time() - t0) / 60:.1f} min", flush=True)
    out = out or str(Path(run_path).with_name("landscape_" + Path(run_path).stem + ".npz"))
    np.savez_compressed(out, **res)
    print("saved", out)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runs")
    r.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS) + list(LEGACY),
                   help="old keys (ilc, map, nofit) are accepted and mapped to the new names")
    r.add_argument("--errors", nargs="+", default=["none"])
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    r.add_argument("--n-iter", type=int, default=DEFAULTS["n_iter"])
    r.add_argument("--ilc-gain", type=float, default=DEFAULTS["ilc_gain"],
                   help="ILC step gain for ilc-nominal and ilc-fitted")
    r.add_argument("--ilc-track", choices=["trajectory", "final"], default=DEFAULTS["ilc_track"],
                   help="ILC steps track the nominal trajectory at all measured times, or the final time only")
    r.add_argument("--rescan-until", type=int, default=None, metavar="K",
                   help="fits may rerun their global search (when chi2/meas > 3) only on the first K "
                        "iterations; later fits only refine (faster when an unmodeled error keeps "
                        "chi2/meas high). Default: always")
    r.add_argument("--fit-until", type=int, default=None, metavar="N",
                   help="refit only on the first N iterations, then keep that model (ILC steps continue)")
    r.add_argument("--probe", choices=list(PROBES), default=DEFAULTS["probe"],
                   help="measurement set: basic = |00>, |++> x 6 single-qubit Paulis; full = 4 computational "
                        "inputs + |++> x (6 Paulis + 9 two-qubit correlators). Shots per iteration scale with it")
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    r.add_argument("--out", default="data/swap")
    L = sub.add_parser("landscape")
    L.add_argument("--run", required=True, help="a run file, e.g. data/swap/ilc_none_seed0.npz")
    L.add_argument("--iters", nargs="+", type=int, default=[1, 2])
    L.add_argument("--grid", type=int, default=121)
    L.add_argument("--range", nargs=2, type=float, default=[-1.5, 1.5], metavar=("LO", "HI"))
    L.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args(argv)

    if a.cmd == "landscape":
        landscape(a.run, a.iters, a.grid, *a.range, workers=a.workers)
        return

    cfg = json.loads(json.dumps(DEFAULTS))
    cfg["n_iter"] = a.n_iter
    cfg["ilc_gain"] = a.ilc_gain
    cfg["ilc_track"] = a.ilc_track
    cfg["rescan_until"] = a.rescan_until
    if a.fit_until is not None and a.fit_until < 1:
        sys.exit("--fit-until must be at least 1")
    cfg["fit_until"] = a.fit_until
    cfg["probe"] = a.probe
    methods = list(dict.fromkeys(LEGACY.get(m, m) for m in a.methods))
    errors = [e for x in a.errors for e in {"hidden": HIDDEN, "unmodeled": UNMODELED}.get(x, [x])]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.json"
    stored = json.loads(cfg_path.read_text()) if cfg_path.exists() else cfg
    if "nofit_gain" in stored:                               # renamed key in older output folders
        stored["ilc_gain"] = stored.pop("nofit_gain")
    stored.setdefault("ilc_track", "trajectory")             # new key; older folders tracked the trajectory
    if "rescan" in stored:                                   # replaced by rescan_until (False meant: never)
        stored["rescan_until"] = None if stored.pop("rescan") else 0
    stored.setdefault("rescan_until", None)                  # new keys; older folders used these defaults
    stored.setdefault("fit_until", None)
    stored.setdefault("probe", "basic")
    if stored != cfg:
        sys.exit(f"{cfg_path} holds a different configuration; use another --out (or delete it).")
    cfg_path.write_text(json.dumps(cfg, indent=1))

    jobs = [(str(out), cfg, m, e, s) for m, e, s in itertools.product(methods, errors, a.seeds)]
    jobs.sort(key=lambda j: j[2] != "map-fit-replan")                   # longest (MAP) runs first
    print(f"{len(jobs)} runs -> {out}/  ({a.workers} workers)", flush=True)
    t0 = time.time()
    if a.workers == 1:
        results = map(run_one, jobs)
    else:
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
