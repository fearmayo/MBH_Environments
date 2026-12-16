#!/usr/bin/env python3
"""
MergerPipeline.py - rebuild the SEEDZ MBH merger catalogue from the raw simulation output.

Everything is set in the CONFIGURATION block below; there are no command-line options.
Run from SEEDZ/Code:

    python MergerPipeline.py

For every run in RUNS, in order (each run's files live in ./<Region>_<Feedback>/):
    1. sinks      CreateSinkPickleFile.read_sink_info     -> sink_particle.pkl, popii_particles.pkl
    2. mergers    DetermineMergers.plot_mergers           -> mergers.pkl
    3. hosts      BHs2Galaxies.build_merger_galaxies      -> merger_galaxies.pkl
    4. sfr_table  build_star_formation_table.build_table  -> star_formation_table.npz
    5. extract    extract_galaxy_properties_parallel.run_extraction -> galaxy_properties.pkl
Then, once all runs of a feedback model in CATALOGUES are done (combining its three regions):
    6. catalogue  MBHEnvCatalogGenerator_SEEDZ.make_catalogue -> MBH_Environment_Catalog_SEEDZ_<Feedback>.hdf5
                  (validated, then copied to ../Catalogues/)
    7. plots      PlotCatalogueContents (../../)         -> Plots_<Feedback>/*.png

Each step runs in its own fresh process, so the multi-GB sink pickles are freed between steps.
The pipeline stops at the first step that fails.
"""

import glob
import multiprocessing as mp
import os
import shutil
import sys
import time

# ============================================================
# CONFIGURATION
# ============================================================

SIM_ROOT = "/data/daxal/ProductionRuns/Renaissance/"

# (Region, Feedback, snapshot directory). Comment a line out to skip that run.
# Note: the FullFeedback simulations live in directories called "Feedback".
RUNS = [
    ("Normal1",  "NoFeedback",   SIM_ROOT + "Normal1/0.5Mpc/NoFeedback/"),
    ("Normal2",  "NoFeedback",   SIM_ROOT + "Normal2/0.5Mpc/NoFeedback/"),
    ("Rarepeak", "NoFeedback",   SIM_ROOT + "Rarepeak/NoFeedback/"),
    ("Normal1",  "WeakFeedback", SIM_ROOT + "Normal1/0.5Mpc/WeakFeedback/"),
    ("Normal2",  "WeakFeedback", SIM_ROOT + "Normal2/0.5Mpc/WeakFeedback/"),
    ("Rarepeak", "WeakFeedback", SIM_ROOT + "Rarepeak/WeakFeedback/"),
    ("Normal1",  "FullFeedback", SIM_ROOT + "Normal1/0.5Mpc/Feedback/"),
    ("Normal2",  "FullFeedback", SIM_ROOT + "Normal2/0.5Mpc/Feedback/"),
    ("Rarepeak", "FullFeedback", SIM_ROOT + "Rarepeak/Feedback/"),
]

# Runs whose sink pickles, merger list, host list and star formation table are already up to date:
# only the extraction is redone for these. Use [] to rebuild everything for every run.
EXTRACT_ONLY = [
    ("Normal1",  "NoFeedback"),        # inputs rebuilt 1-2 Dec 2026, merger masses fixed 16 Dec 2026
    ("Normal2",  "NoFeedback"),
    ("Rarepeak", "NoFeedback"),
]

# Feedback models to build catalogues (and plots) for. Each is built as soon as the last of its
# runs in RUNS is done.
CATALOGUES = ["NoFeedback", "WeakFeedback", "FullFeedback"]

# Steps to run. Set a step to False to reuse the files already on disk.
STEPS = {
    "sinks":     True,
    "mergers":   True,
    "hosts":     True,
    "sfr_table": True,
    "extract":   True,
    "catalogue": True,
    "plots":     True,
}

# True: move the existing sink pickles aside first, so "sinks" does a full rebuild from all the
#       sink_particle_info files. False: CreateSinkPickleFile updates incrementally, which only
#       reads sink_particle_info files it has not seen before and so misses data appended to a
#       file that was still being written when the pickles were last built.
FULL_SINK_REBUILD = True

# Every existing output a run is about to overwrite is first moved to <run dir>/<BACKUP_DIR>/
# (a rename, so no extra disk space or time).
BACKUP_DIR = "old_" + time.strftime("%Y%m%d_%H%M%S")

HUBBLE_PARAMETER = 0.6774   # passed to CreateSinkPickleFile (only used to classify SNe types)

# ============================================================

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_SCRIPT_DIR = os.path.abspath(os.path.join(CODE_DIR, "..", ".."))

# Files each step writes, so they can be backed up before the step runs
STEP_OUTPUTS = {
    "sinks":     ["sink_particle.pkl", "popii_particles.pkl"],
    "mergers":   ["mergers.pkl"],
    "hosts":     ["merger_galaxies.pkl"],
    "sfr_table": ["star_formation_table.npz"],
    "extract":   ["galaxy_properties.pkl"],
}


# ------------------------------------------------------------
# Step functions. Each runs in a fresh child process.
# ------------------------------------------------------------

def step_sinks(region, feedback, snap_base):
    from CreateSinkPickleFile import read_sink_info
    read_sink_info(snap_base=snap_base, cwd_base="./", region=region, feedback_type=feedback,
                   array_length=1, hubble_parameter=HUBBLE_PARAMETER)


def step_mergers(region, feedback, snap_base):
    from DetermineMergers import plot_mergers
    plot_mergers("./%s_%s/" % (region, feedback))


def step_hosts(region, feedback, snap_base):
    from BHs2Galaxies import build_merger_galaxies
    build_merger_galaxies("./%s_%s/" % (region, feedback), snap_base)


def step_sfr_table(region, feedback, snap_base):
    from build_star_formation_table import build_table
    build_table(snap_base, "./%s_%s/" % (region, feedback))


def step_extract(region, feedback, snap_base):
    import extract_galaxy_properties_parallel as ex
    if ex.DEBUG:
        raise RuntimeError("DEBUG = True in extract_galaxy_properties_parallel.py: it would write "
                           "galaxy_properties_DEBUG.pkl, which the catalogue does not read. Set it to False.")
    ex.run_extraction(snap_base, region, feedback)


def step_catalogue(feedback):
    from MBHEnvCatalogGenerator_SEEDZ import make_catalogue
    make_catalogue(feedback)


def step_plots(feedback):
    from MBHEnvCatalogGenerator_SEEDZ import SIMULATION
    catalogue = os.path.abspath("MBH_Environment_Catalog_%s_%s.hdf5" % (SIMULATION, feedback))
    sys.path.insert(0, PLOT_SCRIPT_DIR)
    import PlotCatalogueContents as P
    outdir = "Plots_%s" % feedback
    os.makedirs(outdir, exist_ok=True)
    os.chdir(outdir)                       # the plot script saves into the cwd
    P.plot_catalogue(catalogue)


# ------------------------------------------------------------
# Driver
# ------------------------------------------------------------

def backup(run_dir, names):
    """Move existing files in run_dir to run_dir/BACKUP_DIR before a step overwrites them."""
    for name in names:
        src = os.path.join(run_dir, name)
        if os.path.exists(src):
            dst_dir = os.path.join(run_dir, BACKUP_DIR)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.move(src, os.path.join(dst_dir, name))
            print(f"  backed up {src} -> {dst_dir}/")


def run_step(label, func, *args):
    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}", flush=True)
    t0 = time.time()
    p = mp.get_context("spawn").Process(target=func, args=args)
    p.start()
    p.join()
    if p.exitcode != 0:
        print(f"\n[FAILED] {label} (exit code {p.exitcode}). Stopping pipeline.", flush=True)
        sys.exit(1)
    print(f"[OK] {label} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def check_config():
    """Fail before doing anything if a run's input directories are missing."""
    for region, feedback, snap_base in RUNS:
        for sub in ("sink_particle_info",):
            if not os.path.isdir(os.path.join(snap_base, sub)):
                raise SystemExit(f"{region}_{feedback}: {snap_base}{sub} not found")
        if not glob.glob(os.path.join(snap_base, "snapdir_*")):
            raise SystemExit(f"{region}_{feedback}: no snapdir_* in {snap_base}")


def finish_feedback(feedback):
    if feedback not in CATALOGUES:
        return
    if STEPS["catalogue"]:
        run_step(f"Catalogue {feedback}", step_catalogue, feedback)
    if STEPS["plots"]:
        run_step(f"Plots {feedback}", step_plots, feedback)


def main():
    os.chdir(CODE_DIR)
    check_config()
    t_start = time.time()
    run_steps = [s for s in ("sinks", "mergers", "hosts", "sfr_table", "extract") if STEPS[s]]
    funcs = {"sinks": step_sinks, "mergers": step_mergers, "hosts": step_hosts,
             "sfr_table": step_sfr_table, "extract": step_extract}

    print(f"Runs: {[r + '_' + f for r, f, _ in RUNS]}")
    print(f"Per-run steps: {run_steps}; catalogues for {CATALOGUES if STEPS['catalogue'] else 'none'}")

    for i, (region, feedback, snap_base) in enumerate(RUNS, start=1):
        run_dir = "./%s_%s/" % (region, feedback)
        os.makedirs(run_dir, exist_ok=True)
        steps = run_steps
        if (region, feedback) in EXTRACT_ONLY:
            steps = [st for st in run_steps if st == "extract"]
        for step in steps:
            outputs = STEP_OUTPUTS[step]
            if step == "sinks" and not FULL_SINK_REBUILD:
                outputs = []               # incremental update reads the existing pickles
            backup(run_dir, outputs)
            run_step(f"[run {i}/{len(RUNS)}] {region}_{feedback}: {step}",
                     funcs[step], region, feedback, snap_base)

        if feedback not in [f for _, f, _ in RUNS[i:]]:      # last run of this feedback model
            finish_feedback(feedback)

    for feedback in CATALOGUES:                              # models with no run in RUNS
        if feedback not in [f for _, f, _ in RUNS]:
            finish_feedback(feedback)

    print(f"\nPipeline completed in {(time.time() - t_start) / 3600:.1f} h.")


if __name__ == "__main__":
    main()
