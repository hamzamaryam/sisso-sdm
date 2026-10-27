#!/usr/bin/env python
"""
Run SISSO (via the SISSO++ python bindings, `sissopp`) to find symbolic
regression models for the five single-diode-model (SDM) parameters of the
CEC module database:

    IL  -> I_L_ref   (light / photo-generated current, A)
    Io  -> I_o_ref   (diode reverse saturation current, A)  [fit in log10]
    n   -> n         (diode ideality factor, -)
    Rs  -> R_s       (series resistance, Ohm)
    Rsh -> R_sh_ref  (shunt resistance, Ohm)                [fit in log10,
                      by default as the dimensionless log10(Rsh*Isc/Voc)]

Each target is predicted from datasheet-level quantities only (Isc, Voc,
Imp, Vmp, temperature coefficients, cell count, geometry, NOCT), plus the
categorical datasheet fields Technology (one-hot), Bifacial and BIPV
(binary 0/1), i.e. the inputs a user actually has before an SDM fit exists.
The CEC fit outputs (a_ref, Adjust and the other four SDM parameters) are
deliberately NOT offered as features, to avoid circular models.

Revision (v2) - changes aimed mainly at the poorly fitted Rsh target:
  1. De-duplication (default ON).  ~52 % of CEC rows repeat an identical
     datasheet row (same SDM fit), so a random split leaked copies of
     training rows into the test set and inflated test R2 for ALL targets.
     Rows are now de-duplicated on the datasheet features before splitting.
  2. Physics-derived primary features (default ON), built only from datasheet
     values:  Imp/Isc, 1-Imp/Isc, log10(1-Imp/Isc), Vmp/(Isc-Imp) (shunt-slope
     proxy), Voc/Isc (characteristic resistance), Vmp/Voc, fill factor,
     Voc/Ns and Vmp/Ns.  log10(1-Imp/Isc) is the single strongest Rsh driver.
  3. Dimensionless Rsh target (default ON): fit log10(Rsh*Isc/Voc); metrics
     are additionally reported back-transformed to log10(Rsh) so they stay
     comparable with earlier runs (columns orig_*).
  4. Operator presets (--ops full|reduced) and on-the-fly generation of the
     last rung (--rung-generate 1) so that rung 3 stays tractable.
  5. Multi-task SISSO (--task-by Technology|ImpIsc): one descriptor, separate
     coefficients per group (SISSO++ `task_key`).
  6. Optional residual correction (--gbm-residual): a gradient-boosting model
     trained on the SISSO training residuals; reported as hybrid_* metrics.

Revision (v3) - progress monitoring:
  7. Before each target: estimated feature-space size, estimated RAM and the
     number of l0 combinations each dimension will test (with warnings).
  8. A separate watchdog process (it keeps reporting even while SISSO++ is
     busy in C++) prints a heartbeat every --heartbeat seconds:
        target k/N, stage, dimensions finished, elapsed time, rough ETA,
        CPU use, RAM / swap use, time since SISSO last wrote a file,
     and warns if the run looks stalled (CPU idle) or is swapping.
  9. Everything is also written to <outdir>/progress.log, and the latest
     one-line status to <outdir>/run_status.txt, so a second terminal can
     follow a run with   tail -f runs/progress.log   or   cat runs/run_status.txt

Note on "convergence": with the operator sets used here SISSO has no
iterative optimisation (no parameterised operators), so it cannot get stuck
failing to converge.  A run that seems frozen is either (a) still in the
combinatorial l0 search, whose cost grows like C(dim*sis, dim), or (b) out
of RAM and swapping.  The heartbeat tells these apart: (a) shows ~100 % x
cores CPU, (b) shows low CPU with rising swap.

Method / parameter names follow the SISSO papers and user guide:
  - max_rung        <-> "rung"      (times the operator set is applied)
  - n_dim           <-> "desc_dim"  (max model dimension)
  - n_sis_select    <-> "subs_sis"  (features selected per SIS iteration)
  - n_residual      <-> number of residuals carried to the next SO step
  - n_rung_generate <-> last rung generated on the fly during SIS (saves RAM)
  - task_key        <-> multi-task SISSO (MT-SISSO)

Usage examples:
    python run_sisso_sdm_v2.py                          # all 5 targets, defaults
    python run_sisso_sdm_v2.py --targets n Rs           # subset of targets
    python run_sisso_sdm_v2.py --rung 2 --dim 3 --samples 3000 --sis 20

    # recommended Rsh runs
    python run_sisso_sdm_v2.py --targets Rsh --sis 100 --dim 4
    python run_sisso_sdm_v2.py --targets Rsh --rung 3 --ops reduced \\
        --rung-generate 1 --sis 100 --dim 4 --outdir runs_rsh_r3
    python run_sisso_sdm_v2.py --targets Rsh --task-by ImpIsc --task-bins 3 \\
        --sis 100 --dim 4 --outdir runs_rsh_mt
    python run_sisso_sdm_v2.py --targets Rsh --sis 100 --dim 4 --gbm-residual

    # reproduce the old behaviour (for comparison only - leaky split!)
    python run_sisso_sdm_v2.py --no-dedup --no-physics --no-rsh-norm

Outputs (per target) in  runs/<target>/ :
    data.csv        exact data used (incl. derived features)
    feature_space/  SIS-selected feature spaces
    models/         train/test predictions + model files for each dimension
plus a global summary  runs/summary.csv .
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from sissopp.py_interface import create_inputs, get_fs_solver

try:
    from sissopp.py_interface.estimate_feat_space_size import \
        get_max_number_feats
except Exception:                       # older / newer sissopp layouts
    get_max_number_feats = None

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
CSV_FILE = "CEC_Modules_with_ideality_factor_revised.csv"

# Datasheet features offered to SISSO as the primary feature space (phi_0)
FEATURES = [
    "STC",        # nameplate power at STC (W)
    "PTC",        # power at PVUSA test conditions (W)
    "A_c",        # module area (m^2)
    "N_s",        # number of cells in series
    "I_sc_ref",   # short-circuit current (A)
    "V_oc_ref",   # open-circuit voltage (V)
    "I_mp_ref",   # current at max power (A)
    "V_mp_ref",   # voltage at max power (V)
    "alpha_sc",   # Isc temperature coefficient (A/K)
    "beta_oc",    # Voc temperature coefficient (V/K)
    "T_NOCT",     # nominal operating cell temperature (C)
    "gamma_r",    # power temperature coefficient (%/K)
]

# Physics-derived primary features (datasheet-only, so still non-circular).
# Rsh sets how much current is lost between Isc and the MPP, hence the
# Imp/Isc family; Vmp/(Isc-Imp) is a crude slope (resistance) estimate.
PHYSICS_FEATURES = {
    "Imp_Isc":           lambda d: d.I_mp_ref / d.I_sc_ref,
    "one_m_Imp_Isc":     lambda d: 1.0 - d.I_mp_ref / d.I_sc_ref,
    "log10_one_m_Imp_Isc": lambda d: np.log10(1.0 - d.I_mp_ref / d.I_sc_ref),
    "Rsh_proxy":         lambda d: d.V_mp_ref / (d.I_sc_ref - d.I_mp_ref),
    "R_ch":              lambda d: d.V_oc_ref / d.I_sc_ref,
    "Vmp_Voc":           lambda d: d.V_mp_ref / d.V_oc_ref,
    "FF":                lambda d: (d.I_mp_ref * d.V_mp_ref)
                                   / (d.I_sc_ref * d.V_oc_ref),
    "Voc_cell":          lambda d: d.V_oc_ref / d.N_s,
    "Vmp_cell":          lambda d: d.V_mp_ref / d.N_s,
}

# Categorical datasheet columns, one-hot / binary encoded into 0-1 indicator
# features.  Indicators are valid SISSO primary features: products with the
# numeric features act as category-specific interaction terms, while invalid
# candidates (log/inv/div of a column containing 0) are rejected automatically
# during feature-space construction.
CATEGORICAL = {
    "Technology": "onehot",   # Mono-c-Si / Multi-c-Si / Thin Film
    "Bifacial":   "binary",   # already 0/1 (read as strings)
    "BIPV":       "binary",   # Y/N -> 1/0
}

# CdTe (20 modules) and CIGS (8) are too rare to learn their own indicator,
# especially after subsampling; fold them into the generic Thin Film class.
CATEGORY_MERGE = {
    "Technology": {"CdTe": "Thin Film", "CIGS": "Thin Film"},
}

# name -> (csv column, fit log10 of the target?)
# Io spans ~6 orders of magnitude and Rsh is heavy-tailed, so both are fit
# in log10 space (standard practice; see e.g. De Soto-type parameter fits).
TARGETS = {
    "IL":  ("I_L_ref",   False),
    "Io":  ("I_o_ref",   True),
    "n":   ("n",         False),
    "Rs":  ("R_s",       False),
    "Rsh": ("R_sh_ref",  True),
}

# Operator sets used to build the feature space (rung by rung).
# "reduced" drops exp / cb / abs_diff, which rarely help here but blow up the
# feature space; use it for rung 3.
OP_SETS = {
    "full": [
        "add", "sub", "abs_diff", "mult", "div", "inv",
        "sq", "cb", "sqrt", "cbrt", "log", "exp",
    ],
    "reduced": [
        "add", "sub", "mult", "div", "inv", "sq", "sqrt", "cbrt", "log",
    ],
}


# --------------------------------------------------------------------------
# Data handling
# --------------------------------------------------------------------------
def encode_categoricals(raw):
    """Encode CATEGORICAL columns as 0/1 features; return (DataFrame, names)."""
    enc = pd.DataFrame(index=raw.index)
    for col, kind in CATEGORICAL.items():
        vals = raw[col].astype(str).str.strip()
        vals = vals.where(~raw[col].isna())          # keep NaN as NaN
        vals = vals.replace(CATEGORY_MERGE.get(col, {}))
        if kind == "binary":
            mapping = {"0": 0.0, "1": 1.0, "N": 0.0, "Y": 1.0}
            enc[col] = vals.map(mapping)
        else:  # one-hot; sanitize names so SISSO expressions stay parseable
            dummies = pd.get_dummies(vals, prefix=col, dtype=float)
            dummies.columns = [
                "".join(ch if ch.isalnum() else "_" for ch in c)
                for c in dummies.columns
            ]
            # rows where the category was NaN must not become all-zero
            dummies[raw[col].isna()] = np.nan
            enc = enc.join(dummies)
    return enc, list(enc.columns)


def load_data(csv_file, physics=True, dedup=True):
    """CEC csv is transposed (modules as columns); return numeric DataFrame
    with encoded categorical (+ optional physics) features, the feature-name
    list, and the names of the one-hot Technology columns."""
    raw = pd.read_csv(csv_file, index_col=0).T
    cat_df, cat_names = encode_categoricals(raw)
    cols = FEATURES + [c for c, _ in TARGETS.values()]
    df = raw[cols].apply(pd.to_numeric, errors="coerce").join(cat_df)
    df["Technology_label"] = (raw["Technology"].astype(str).str.strip()
                              .replace(CATEGORY_MERGE["Technology"]))
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    # physical sanity: currents/resistances/ideality must be positive
    for col in ["I_L_ref", "I_o_ref", "n", "R_s", "R_sh_ref", "I_sc_ref",
                "V_oc_ref", "N_s", "A_c", "I_mp_ref", "V_mp_ref"]:
        df = df[df[col] > 0]
    df = df[df.I_mp_ref < df.I_sc_ref]          # needed for 1-Imp/Isc > 0

    n_before = len(df)
    if dedup:
        # identical datasheet rows carry identical SDM fits -> keep one copy,
        # otherwise the random train/test split leaks training rows
        key_cols = FEATURES + cat_names
        df = df.loc[~df[key_cols].round(6).duplicated(keep="first")]
        print(f"De-duplication: {n_before} -> {len(df)} unique datasheet rows")

    phys_names = []
    if physics:
        for name, fn in PHYSICS_FEATURES.items():
            df[name] = fn(df)
            phys_names.append(name)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

    # SISSO++ sample ids must not contain commas/whitespace issues
    df.index = [str(i).replace(",", "_").replace(" ", "_") for i in df.index]
    tech_cols = [c for c in cat_names if c.startswith("Technology_")]
    return df, FEATURES + phys_names + cat_names, tech_cols


def add_task_column(data, df, args):
    """Return (data with a 'task' column, task key) for multi-task SISSO."""
    if args.task_by == "Technology":
        data["task"] = df.loc[data.index, "Technology_label"].str.replace(
            r"[^A-Za-z0-9]", "_", regex=True).values
    elif args.task_by == "ImpIsc":
        ratio = df.loc[data.index, "I_mp_ref"] / df.loc[data.index, "I_sc_ref"]
        q = pd.qcut(ratio, args.task_bins, labels=False, duplicates="drop")
        data["task"] = [f"ImpIsc_q{int(v) + 1}" for v in q]
    else:
        return data, None
    # SISSO++ groups samples task by task (sorted task names); sorting here
    # keeps our row order identical to SISSO's so predictions can be mapped
    data = data.sort_values("task", kind="stable")
    print(f"Tasks ({args.task_by}): "
          f"{data['task'].value_counts().sort_index().to_dict()}")
    return data, "task"


def r2(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def read_model_dat(workdir, split, dim):
    """Read SISSO++ models/<split>_dim_<dim>_model_0.dat -> DataFrame indexed
    by sample id with columns prop (true) and est (SISSO estimate)."""
    path = os.path.join(workdir, "models", f"{split}_dim_{dim}_model_0.dat")
    if not os.path.exists(path):
        return None
    t = pd.read_csv(path, comment="#", header=None, skipinitialspace=True)
    out = pd.DataFrame({"prop": t[1].to_numpy(), "est": t[2].to_numpy()},
                       index=t[0].astype(str).str.strip())
    return out


def rmse(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


# --------------------------------------------------------------------------
# Progress reporting
# --------------------------------------------------------------------------
LOG_FILE = None          # set in main(): <outdir>/progress.log


def log(msg):
    """Timestamped print (flushed) + append to progress.log."""
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    if LOG_FILE:
        try:
            with open(LOG_FILE, "a") as fh:
                fh.write(line + "\n")
        except OSError:
            pass


def fmt_time(sec):
    sec = int(max(sec, 0))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def fmt_bytes(b):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if b < 1024 or unit == "TB":
            return f"{b:.1f} {unit}"
        b /= 1024.0


def mem_available():
    """Available system RAM in bytes (Linux /proc/meminfo), else None."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def l0_combinations(sis, dim):
    """Number of descriptor combinations the l0 step tests at dimension dim
    (SISSO++ searches all dim-tuples of the dim*sis SIS-selected features)."""
    return math.comb(sis * dim, dim)


def preflight(name, n_prim, n_train, args):
    """Print size / memory / l0-cost estimates before a target starts."""
    if get_max_number_feats is not None:
        try:
            n_max = get_max_number_feats(OP_SETS[args.ops], n_prim, args.rung)
            log(f"[{name}] pre-flight: <= {n_max:,} candidate features at "
                f"rung {args.rung} (loose upper bound; invalid and duplicate "
                f"features are removed while building)")
        except Exception as exc:                       # estimate only
            log(f"[{name}] pre-flight size estimate failed: {exc}")
    avail = mem_available()
    if avail:
        log(f"[{name}] pre-flight: {fmt_bytes(avail)} RAM available "
            f"(live RAM / swap use is shown in every heartbeat)")
    parts = []
    for d in range(1, args.dim + 1):
        parts.append(f"{d}D: {l0_combinations(args.sis, d):.3g}")
    log(f"[{name}] pre-flight: l0 combinations to test -> " + ", ".join(parts))
    worst = l0_combinations(args.sis, args.dim)
    if worst > 1e8:
        log(f"[{name}] WARNING: {args.dim}D l0 search tests {worst:.3g} "
            f"combinations - this step may take hours. Lower --sis or "
            f"--dim if that is too slow.")


def _proc_stats(pid):
    """(cpu_seconds, rss_bytes, swap_bytes) of a process from /proc."""
    cpu = rss = swap = None
    try:
        with open(f"/proc/{pid}/stat") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
        tck = os.sysconf("SC_CLK_TCK")
        cpu = (int(fields[11]) + int(fields[12])) / tck   # utime + stime
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
                elif line.startswith("VmSwap:"):
                    swap = int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        pass
    return cpu, rss, swap


def _monitor_loop(pid, state_file, log_file, status_file, interval,
                  stall_min, stop_event):
    """Runs in a separate process: SISSO++ holds the Python GIL while it
    works in C++, so an ordinary thread inside the main process would freeze
    together with it."""
    global LOG_FILE
    LOG_FILE = log_file
    last_cpu, last_t = _proc_stats(pid)[0], time.time()
    idle_since = None
    max_swap = 0
    while not stop_event.wait(interval):
        if not os.path.exists(f"/proc/{pid}"):
            break
        try:
            with open(state_file) as fh:
                st = json.load(fh)
        except (OSError, ValueError):
            continue
        now = time.time()
        cpu, rss, swap = _proc_stats(pid)
        cpu_pct = None
        if cpu is not None and last_cpu is not None and now > last_t:
            cpu_pct = 100.0 * (cpu - last_cpu) / (now - last_t)
        last_cpu, last_t = cpu, now

        # which dimensions have finished? SISSO++ writes
        # models/train_dim_<d>_model_0.dat as soon as dimension d is done
        wd, dim_max = st["workdir"], st["dim"]
        t0 = st["fit_start"] or st["target_start"]
        done_t = {}
        for d in range(1, dim_max + 1):
            f = os.path.join(wd, "models", f"train_dim_{d}_model_0.dat")
            if os.path.exists(f) and os.path.getmtime(f) >= t0 - 1:
                done_t[d] = os.path.getmtime(f) - t0
        n_done = len(done_t)

        # last time SISSO wrote anything in the target directory
        last_write = None
        for root, _, files in os.walk(wd):
            for f in files:
                try:
                    m = os.path.getmtime(os.path.join(root, f))
                except OSError:
                    continue
                last_write = m if last_write is None else max(last_write, m)

        stage = st["stage"]
        if stage == "fitting":
            stage = (f"SIS + l0 search, dimension {n_done + 1}/{dim_max}"
                     if n_done < dim_max else "writing output files")

        # rough ETA: t_d ~ t_SIS + c * C(d*sis, d); calibrated on finished dims
        eta = None
        if st["stage"] == "fitting" and 1 in done_t and n_done < dim_max:
            sis = st["sis"]
            t_sis = done_t[1]
            c = 0.0
            if n_done >= 2:
                dt = done_t[n_done] - done_t[n_done - 1]
                c = max(dt - t_sis, 0.0) / l0_combinations(sis, n_done)
            remaining = sum(t_sis + c * l0_combinations(sis, d)
                            for d in range(n_done + 1, dim_max + 1))
            elapsed_in_dim = (now - t0) - done_t[n_done]
            eta = max(remaining - elapsed_in_dim, 0.0)

        parts = [f"[{st['target']}] target {st['index']}/{st['n_targets']}",
                 stage,
                 f"dims done {n_done}/{dim_max}",
                 f"elapsed {fmt_time(now - st['target_start'])}"]
        if eta is not None:
            parts.append(f"ETA ~{fmt_time(eta)}"
                         + ("" if n_done >= 2 else " (lower bound)"))
        if cpu_pct is not None:
            parts.append(f"CPU {cpu_pct:.0f}%")
        if rss is not None:
            parts.append(f"RAM {fmt_bytes(rss)}")
        if swap:
            parts.append(f"swap {fmt_bytes(swap)}")
        if last_write is not None:
            parts.append(f"last file write {fmt_time(now - last_write)} ago")
        line = " | ".join(parts)
        log("HEARTBEAT " + line)
        try:
            with open(status_file, "w") as fh:
                fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {line}\n")
        except OSError:
            pass

        # stall / swap diagnostics
        if cpu_pct is not None and cpu_pct < 5.0:
            idle_since = idle_since or now
            if now - idle_since >= stall_min * 60:
                log(f"WARNING [{st['target']}]: CPU < 5 % for "
                    f"{fmt_time(now - idle_since)} - the run looks STALLED "
                    f"(if swap is growing it is out of RAM). Consider Ctrl+C "
                    f"and re-running with --rung-generate 1 / --ops reduced /"
                    f" smaller --samples or --sis.")
        else:
            idle_since = None
        avail = mem_available()
        if avail is not None and avail < 300 * 1024 ** 2:
            log(f"WARNING [{st['target']}]: only {fmt_bytes(avail)} of RAM "
                f"left on this machine - the run may start swapping or be "
                f"killed.")
        if swap and swap > max(max_swap * 1.2, 256 * 1024 ** 2):
            log(f"WARNING [{st['target']}]: process is using "
                f"{fmt_bytes(swap)} of swap - out of RAM, progress will be "
                f"very slow.")
            max_swap = swap


class ProgressMonitor:
    """Starts the watchdog process and keeps the shared state file current."""

    def __init__(self, outdir, interval, stall_min):
        outdir = os.path.abspath(outdir)
        self.state_file = os.path.join(outdir, ".progress_state.json")
        self.status_file = os.path.join(outdir, "run_status.txt")
        self.state = {}
        self.stop_event = mp.Event()
        self.proc = None
        if interval > 0 and os.path.exists(f"/proc/{os.getpid()}"):
            self.proc = mp.Process(
                target=_monitor_loop,
                args=(os.getpid(), self.state_file, LOG_FILE,
                      self.status_file, interval, stall_min, self.stop_event),
                daemon=True)

    def update(self, **kw):
        self.state.update(kw)
        tmp = self.state_file + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.state, fh)
        os.replace(tmp, self.state_file)

    def __enter__(self):
        if self.proc:
            self.proc.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        if self.proc:
            self.proc.join(timeout=5)
        for f in (self.state_file,):
            try:
                os.remove(f)
            except OSError:
                pass
        return False


# --------------------------------------------------------------------------
# One SISSO run
# --------------------------------------------------------------------------
def run_target(name, df, features, tech_cols, args, monitor=None,
               index=1, n_targets=1):
    """Run one SISSO regression in its own working directory."""
    t_start = time.time()
    prop_col, use_log = TARGETS[name]
    rng = np.random.default_rng(args.seed)

    feats = list(features)
    if args.task_by == "Technology":
        # indicators are constant within each task -> collinear with the
        # per-task intercept; drop them
        feats = [f for f in feats if f not in tech_cols]

    data = df[feats + [prop_col]].copy()
    if args.samples and args.samples < len(data):
        data = data.iloc[np.sort(rng.choice(len(data), args.samples,
                                            replace=False))]

    # ---- target transform; `offset` maps the fitted target back to the
    #      conventional scale (log10 X or X):  y_conv = y_fit + offset
    prop_key = prop_col
    offset = np.zeros(len(data))
    conv_label = prop_col
    if use_log:
        conv_label = f"log10_{prop_col}"
        if name == "Rsh" and args.rsh_norm:
            # dimensionless: Rsh / (Voc/Isc)
            prop_key = "log10_Rsh_norm"
            offset = np.log10(df.loc[data.index, "V_oc_ref"]
                              / df.loc[data.index, "I_sc_ref"]).to_numpy()
            data[prop_key] = np.log10(data[prop_col]) - offset
        else:
            prop_key = conv_label
            data[prop_key] = np.log10(data[prop_col])
        data = data.drop(columns=[prop_col])
    data["_offset"] = offset

    data, task_key = add_task_column(data, df, args)
    offset = data.pop("_offset").to_numpy()

    n_test = int(round(args.test_frac * len(data)))
    test_inds = sorted(rng.choice(len(data), n_test, replace=False).tolist())
    test_set = set(test_inds)
    train_inds = [i for i in range(len(data)) if i not in test_set]

    workdir = os.path.abspath(os.path.join(args.outdir, name))
    os.makedirs(workdir, exist_ok=True)

    preflight(name, len(feats), len(train_inds), args)
    if monitor:
        monitor.update(target=name, index=index, n_targets=n_targets,
                       workdir=workdir, dim=args.dim, sis=args.sis,
                       target_start=t_start, fit_start=None,
                       stage="building feature space (rung by rung)")

    root = os.getcwd()
    os.chdir(workdir)
    try:
        # sissopp's create_inputs needs a csv path (bool(DataFrame) raises);
        # the file also records exactly what data this run used
        data.to_csv("data.csv")
        kw = dict(
            df="data.csv",
            prop_key=prop_key,
            prop_label=prop_key,
            leave_out_inds=test_inds,
            allowed_ops=OP_SETS[args.ops],
            max_rung=args.rung,
            n_dim=args.dim,
            n_sis_select=args.sis,
            n_residual=args.residual,
            n_models_store=1,
            cross_cor_max=args.cross_cor,
            calc_type="regression",
        )
        if args.rung_generate:
            kw["n_rung_generate"] = args.rung_generate
        if task_key:
            kw["task_key"] = task_key
        log(f"[{name}] building feature space (rung {args.rung}, "
            f"{len(feats)} primary features, {len(train_inds)} train / "
            f"{len(test_inds)} test samples) ...")
        inputs = create_inputs(**kw)
        feat_space, solver = get_fs_solver(inputs, allow_overwrite=True)
        log(f"[{name}] feature space built in "
            f"{fmt_time(time.time() - t_start)}: {feat_space.n_feat:,} "
            f"features after rung {args.rung}")
        t_fit = time.time()
        if monitor:
            monitor.update(fit_start=t_fit, stage="fitting")
        log(f"[{name}] starting SIS + l0 search for dimensions 1..{args.dim}"
            f" (heartbeat every {args.heartbeat}s; follow with "
            f"'tail -f {os.path.join(args.outdir, 'progress.log')}')")
        solver.fit()
        log(f"[{name}] SIS + l0 finished in {fmt_time(time.time() - t_fit)}")
        if monitor:
            monitor.update(stage="post-processing (metrics / GBM)")
    finally:
        os.chdir(root)

    rows = []
    for dim_models in solver.models:
        best = dim_models[0]
        row = {
            "target": name,
            "property": prop_key,
            "task_by": args.task_by,
            "dimension": best.n_dim,
            "n_train": best.n_samp_train,
            "n_test": best.n_samp_test,
            "train_rmse": best.rmse,
            "test_rmse": best.test_rmse,
            "train_r2": best.r2,
            "test_r2": best.test_r2,
            "train_mae": best.mae,
            "test_mae": best.test_mae,
            "model": str(best),
        }
        dat = os.path.join(workdir, "models",
                           f"train_dim_{best.n_dim}_model_0.dat")
        if os.path.exists(dat):
            row["dim_done_after_s"] = round(os.path.getmtime(dat) - t_fit, 1)

        # Read SISSO's own prediction files (keyed by sample id) so the
        # mapping back to our rows never depends on internal sample order.
        tr_df = read_model_dat(workdir, "train", best.n_dim)
        te_df = read_model_dat(workdir, "test", best.n_dim)
        if tr_df is None or te_df is None:
            log(f"[{name}] warning: model .dat files not found; "
                f"back-transformed / hybrid metrics skipped")
        else:
            off_s = pd.Series(offset, index=data.index.astype(str).str.strip())
            X_df = data[feats].copy()
            X_df.index = off_s.index
            fit, pred = tr_df["est"].to_numpy(), te_df["est"].to_numpy()
            y_te = te_df["prop"].to_numpy() + off_s[te_df.index].to_numpy()
            off_te = off_s[te_df.index].to_numpy()
            row.update({
                "orig_scale": conv_label,
                "orig_test_rmse": rmse(y_te, pred + off_te),
                "orig_test_r2": r2(y_te, pred + off_te),
            })
            if args.gbm_residual:
                from sklearn.ensemble import HistGradientBoostingRegressor
                gbm = HistGradientBoostingRegressor(
                    max_iter=400, learning_rate=0.05, random_state=args.seed)
                gbm.fit(X_df.loc[tr_df.index].to_numpy(),
                        tr_df["prop"].to_numpy() - fit)
                hyb = (pred + gbm.predict(X_df.loc[te_df.index].to_numpy())
                       + off_te)
                row.update({
                    "hybrid_test_rmse": rmse(y_te, hyb),
                    "hybrid_test_r2": r2(y_te, hyb),
                })
        rows.append(row)

        msg = (f"[{name}] {best.n_dim}D  train RMSE={best.rmse:.4g}  "
               f"test RMSE={best.test_rmse:.4g}  test R2={best.test_r2:.4f}")
        if "orig_test_r2" in row and prop_key != conv_label:
            msg += f"  | {conv_label} test R2={row['orig_test_r2']:.4f}"
        if "hybrid_test_r2" in row:
            msg += f"  | +GBM residual test R2={row['hybrid_test_r2']:.4f}"
        log(msg)
        log(f"        {best}")
    log(f"[{name}] target {index}/{n_targets} done in "
        f"{fmt_time(time.time() - t_start)}")
    for row in rows:
        row["target_runtime_s"] = round(time.time() - t_start, 1)
    return rows


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--targets", nargs="+", default=list(TARGETS),
                   choices=list(TARGETS), help="targets to fit")
    p.add_argument("--csv", default=CSV_FILE, help="input csv file")
    p.add_argument("--rung", type=int, default=2,
                   help="feature-space rung (default 2)")
    p.add_argument("--dim", type=int, default=3,
                   help="max descriptor dimension (default 3)")
    p.add_argument("--sis", type=int, default=20,
                   help="features per SIS iteration (default 20; "
                        "100-200 recommended for Rsh)")
    p.add_argument("--residual", type=int, default=10,
                   help="residuals carried between SO steps (default 10)")
    p.add_argument("--ops", choices=list(OP_SETS), default="full",
                   help="operator set (default full; use 'reduced' with "
                        "--rung 3)")
    p.add_argument("--rung-generate", type=int, default=0, choices=[0, 1],
                   help="generate the last rung on the fly during SIS "
                        "(SISSO++ n_rung_generate; 1 saves RAM at rung 3)")
    p.add_argument("--cross-cor", type=float, default=1.0,
                   help="max cross-correlation between selected features "
                        "(default 1.0 = off; e.g. 0.95 diversifies SIS)")
    p.add_argument("--task-by", choices=["none", "Technology", "ImpIsc"],
                   default="none",
                   help="multi-task SISSO grouping (default none)")
    p.add_argument("--task-bins", type=int, default=2,
                   help="number of Imp/Isc quantile groups for "
                        "--task-by ImpIsc (default 2)")
    p.add_argument("--no-dedup", dest="dedup", action="store_false",
                   help="keep duplicate datasheet rows (leaky split)")
    p.add_argument("--no-physics", dest="physics", action="store_false",
                   help="do not add physics-derived features")
    p.add_argument("--no-rsh-norm", dest="rsh_norm", action="store_false",
                   help="fit log10(Rsh) instead of log10(Rsh*Isc/Voc)")
    p.add_argument("--gbm-residual", action="store_true",
                   help="also fit a gradient-boosting residual correction "
                        "and report hybrid metrics")
    p.add_argument("--samples", type=int, default=3000,
                   help="random subsample size, 0 = all unique modules "
                        "(~11k after de-duplication; default 3000)")
    p.add_argument("--test-frac", type=float, default=0.2,
                   help="fraction held out as test set (default 0.2)")
    p.add_argument("--seed", type=int, default=0, help="random seed")
    p.add_argument("--outdir", default="runs", help="output directory")
    p.add_argument("--heartbeat", type=int, default=30,
                   help="seconds between progress heartbeats "
                        "(default 30; 0 = off)")
    p.add_argument("--stall-minutes", type=float, default=10.0,
                   help="warn if CPU stays idle this long (default 10)")
    args = p.parse_args()

    global LOG_FILE
    os.makedirs(args.outdir, exist_ok=True)
    LOG_FILE = os.path.abspath(os.path.join(args.outdir, "progress.log"))
    t_run = time.time()
    log(f"===== run started: {' '.join(sys.argv)} =====")
    log(f"settings: rung={args.rung} dim={args.dim} sis={args.sis} "
        f"residual={args.residual} ops={args.ops} "
        f"rung_generate={args.rung_generate} samples={args.samples} "
        f"task_by={args.task_by} outdir={args.outdir}")

    csv = args.csv if os.path.exists(args.csv) else \
        os.path.join(os.path.dirname(os.path.abspath(__file__)), args.csv)
    df, features, tech_cols = load_data(csv, physics=args.physics,
                                        dedup=args.dedup)
    n_phys = len(PHYSICS_FEATURES) if args.physics else 0
    log(f"Loaded {len(df)} modules with complete data "
        f"({len(features)} features: {len(FEATURES)} datasheet, "
        f"{n_phys} physics-derived, "
        f"{len(features) - len(FEATURES) - n_phys} encoded categorical)")

    out_path = os.path.join(args.outdir, "summary.csv")
    summary = []
    n_targets = len(args.targets)
    with ProgressMonitor(args.outdir, args.heartbeat,
                         args.stall_minutes) as monitor:
        for k, name in enumerate(args.targets, start=1):
            log(f"===== [{k}/{n_targets}] SISSO regression for {name} "
                f"({TARGETS[name][0]}) =====")
            summary.extend(run_target(name, df, features, tech_cols, args,
                                      monitor=monitor, index=k,
                                      n_targets=n_targets))
            # save after every target, so finished results survive a crash
            pd.DataFrame(summary).to_csv(out_path, index=False)
            log(f"progress: {k}/{n_targets} targets done, total elapsed "
                f"{fmt_time(time.time() - t_run)}")

    out = pd.DataFrame(summary)
    out.to_csv(out_path, index=False)
    try:
        with open(os.path.join(args.outdir, "run_status.txt"), "w") as fh:
            fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  FINISHED all "
                     f"{n_targets} targets in "
                     f"{fmt_time(time.time() - t_run)}\n")
    except OSError:
        pass
    log(f"===== run finished in {fmt_time(time.time() - t_run)} =====")
    print(f"\nSummary written to {out_path}")
    show = ["target", "property", "dimension", "train_rmse", "test_rmse",
            "test_r2"]
    show += [c for c in ["orig_test_r2", "hybrid_test_r2"] if c in out]
    print(out[show].to_string(index=False))


if __name__ == "__main__":
    main()
