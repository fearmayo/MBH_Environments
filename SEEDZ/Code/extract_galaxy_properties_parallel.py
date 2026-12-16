#!/usr/bin/env python3
import numpy as np
import h5py
import pickle
import glob
import os
import logging
import multiprocessing as mp
import matplotlib.pyplot as plt
from catalogue_v2_fields import (SnapshotCells, SnapshotStars, bh_times, compute_v2_fields, half_mass_radius,
                                 load_lowres_dm, nearest_distance_kpc, stellar_mass_formed)

#Script Purpose
#loads all merger‑host galaxies from your Step 2 catalogue and, for each snapshot, extracts the gas, stellar, DM, metallicity, R50, and BH remnant mass for each merger event.
#runs these extractions in parallel (one task per snapshot) and writes a pickle file containing a dictionary GalaxyID → {environment properties}.
#This pickle is the final structured dataset used to generate science plots — no rerunning of the extraction is required unless you want to recompute the physical quantities.
#Now also extracts Subfind halo properties (M200, R200, SubhaloMassType) for each merger event.

# ============================================================
# RUN CONFIGURATION - edit these, then run:  python extract_galaxy_properties_parallel.py
# (this block is the record of what a given run used)
# ============================================================
SNAP_BASE = "/data/daxal/ProductionRuns/Renaissance/Normal1/0.5Mpc/Feedback/"                    # simulation output directory (contains snapdir_NNN and the groups_NNN Subfind dirs)
FEEDBACK  = "FullFeedback"                    # "FullFeedback" | "WeakFeedback" | "NoFeedback"
REGION    = "Normal1"                    # "Normal1" | "Normal2" | "Rarepeak"

# Files, all read from / written to the run directory below
SINKS_FILE      = "sink_particle.pkl"
MERGERS_FILE    = "mergers.pkl"
GALAXIES_FILE   = "merger_galaxies.pkl"
FORMATION_FILE  = "star_formation_table.npz"     # star ID -> formation time, initial mass (build_star_formation_table.py)
OUTFILE         = "galaxy_properties.pkl"
OUTFILE_DEBUG   = "galaxy_properties_DEBUG.pkl"   # used instead of OUTFILE when DEBUG = True, so a test run cannot overwrite real results

RUN_DIR = "./%s_%s/" % (REGION, FEEDBACK)         # e.g. ./Normal1_FullFeedback/

# ============================================================
# CONFIGURATION
# ============================================================
R_PROP_KPC = 1.0              # physical radius for environment sampling (aperture)
HOSTS_PER_TASK = 64           # mergers of one snapshot handled together by one worker
N_WORKERS = 32
MAX_SUBFIND_OFFSET_KPC = 0.5  # use the subhalo only if the BH is this close to its centre
MAX_MATCH_DIST_KPC = 10.0     # maximum distance for BH-subhalo matching
DEBUG = False                  # serial mode with limited tasks for debugging; set False for production
DEBUG_NTASKS = 5              # number of tasks to process in debug mode

# Plot styling (matching plot_mergers.py)
plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 20,
    "axes.titlesize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "figure.titlesize": 24,
    "lines.linewidth": 2,
    "axes.linewidth": 1.8,
    "xtick.major.width": 1.6,
    "ytick.major.width": 1.6,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)

# ============================================================
# UTILITIES
# ============================================================

def compute_metallicity(g_sne, g_mass):
    """Metallicity in Z/Zsun using SneTracerField."""
    Z = np.divide(g_sne, g_mass,
                  out=np.zeros_like(g_sne),
                  where=g_mass > 0)
    Z /= 0.02
    Z[Z < 1e-20] = 1e-20
    return Z


# ============================================================
# SUBFIND UTILITIES
# ============================================================

def load_subfind(snap, snap_base):
    """
    Load and concatenate all Subfind FOF/subhalo files for a given snapshot.
    Converts positions and radii to physical kpc, masses to Msun.
    snap_base: base directory containing both snapdir_NNN and groups_NNN directories.
    """
    pattern = f"{snap_base}/groups_{snap:03d}/fof_subhalo_tab_{snap:03d}.*.hdf5"
    files = sorted(glob.glob(pattern), key=lambda x: int(x.split(".")[-2]))

    if not files:
        logging.warning(f"[Subfind snap {snap}] No subfind files found at {pattern}")
        return None

    with h5py.File(files[0], "r") as f:
        header = dict(f["Header"].attrs)

    h = float(header.get("HubbleParam", 0.674))
    z = float(header["Redshift"])
    a = 1.0 / (1.0 + z)

    subhalo_pos, subhalo_mass_type, subhalo_halfrad, subhalo_group_nr = [], [], [], []
    group_r200, group_m200, group_firstsub  = [], [], []
    subhalo_len, group_len, group_nsubs = [], [], []

    for fname in files:
        with h5py.File(fname, "r") as f:
            if f["Header"].attrs["Nsubhalos_ThisFile"] > 0:
                subhalo_pos.append(f["Subhalo/SubhaloPos"][:])
                subhalo_mass_type.append(f["Subhalo/SubhaloMassType"][:])
                subhalo_halfrad.append(f["Subhalo/SubhaloHalfmassRadType"][:])
                subhalo_group_nr.append(f["Subhalo/SubhaloGroupNr"][:])
                subhalo_len.append(f["Subhalo/SubhaloLenType"][:])
            if f["Header"].attrs["Ngroups_ThisFile"] > 0:
                group_r200.append(f["Group/Group_R_Crit200"][:])
                group_m200.append(f["Group/Group_M_Crit200"][:])
                group_firstsub.append(f["Group/GroupFirstSub"][:])
                group_len.append(f["Group/GroupLenType"][:])
                group_nsubs.append(f["Group/GroupNsubs"][:])

    if not subhalo_pos:
        logging.warning(f"[Subfind snap {snap}] No subhalos found in any file")
        return None

    subhalo_pos       = np.concatenate(subhalo_pos, axis=0)
    subhalo_mass_type = np.concatenate(subhalo_mass_type, axis=0)
    subhalo_halfrad   = np.concatenate(subhalo_halfrad, axis=0)
    subhalo_group_nr  = np.concatenate(subhalo_group_nr, axis=0).astype(int)
    group_r200        = np.concatenate(group_r200, axis=0)
    group_m200        = np.concatenate(group_m200, axis=0)
    group_firstsub    = np.concatenate(group_firstsub, axis=0).astype(int) 
    # Index of each subhalo's first particle, per type. Snapshots are stored group by group, and
    # within a group subhalo by subhalo, so a subhalo's particles are [offset, offset + length).
    subhalo_len = np.concatenate(subhalo_len, axis=0).astype(np.int64)
    group_len   = np.concatenate(group_len, axis=0).astype(np.int64)
    group_nsubs = np.concatenate(group_nsubs, axis=0).astype(int)
    group_off   = np.cumsum(group_len, axis=0) - group_len
    subhalo_off = np.zeros_like(subhalo_len)
    for g in np.nonzero(group_nsubs > 0)[0]:
        s = slice(group_firstsub[g], group_firstsub[g] + group_nsubs[g])
        subhalo_off[s] = group_off[g] + np.cumsum(subhalo_len[s], axis=0) - subhalo_len[s]
    # Positions and radii kept in raw comoving kpc/h for matching
    # Masses converted: code units (1e10 Msun/h) → Msun
    subhalo_mass_msun = subhalo_mass_type * 1e10 / h
    group_m200_msun   = group_m200 * 1e10 / h

    logging.info(f"[Subfind snap {snap}] Loaded {len(subhalo_pos)} subhalos, {len(group_r200)} groups")

    return {
        "subhalo_pos":       subhalo_pos,             # (N, 3) comoving kpc/h — for matching
        "subhalo_mass_type": subhalo_mass_msun,       # (N, 6) Msun — index 0=gas,1=DM,4=stars,5=sinks
        "subhalo_halfrad":   subhalo_halfrad,         # (N, 6) comoving kpc/h — converted to physical on output
        "subhalo_group_nr":  subhalo_group_nr,        # (N,) index into group arrays
        "group_r200":        group_r200,              # (M,) comoving kpc/h — converted to physical on output
        "group_m200":        group_m200_msun,         # (M,) Msun
        "group_firstsub":    group_firstsub,
        "subhalo_len":       subhalo_len,             # (N, 6) particles per type
        "subhalo_off":       subhalo_off,             # (N, 6) index of the first particle per type
        "h": h, "z": z, "a": a,
    }


def match_bh_to_subhalo(bh_pos_code, subfind):
    """
    Match a BH position to the nearest subhalo.
    All positions are in comoving kpc/h for consistent matching.
    Radii converted to physical kpc on output.
    Returns match dict or None if no subhalo within MAX_MATCH_DIST_KPC (physical kpc).
    Note: SubhaloMassType[:,5] includes both BH sinks and stellar sinks —
    SnapshotStars.bound removes the BHs.
    """
    h = subfind["h"]
    a = subfind["a"]

    # BH position is already in comoving kpc/h (code_length units)
    bh_pos_raw = np.array(bh_pos_code)  # comoving kpc/h

    # Subfind positions are also in comoving kpc/h — match in same units
    dists_comoving = np.linalg.norm(subfind["subhalo_pos"] - bh_pos_raw, axis=1)
    idx = np.argmin(dists_comoving)

    # Convert match distance to physical kpc for threshold check and output
    min_dist_phys = float(dists_comoving[idx]) * a / h

    if min_dist_phys > MAX_MATCH_DIST_KPC:
        logging.warning(f"BH match distance {min_dist_phys:.2f} kpc exceeds {MAX_MATCH_DIST_KPC} kpc threshold — no host subhalo")
        return None

    group_idx = int(subfind["subhalo_group_nr"][idx])
    # Central = this subhalo IS its group's first (most massive) subhalo
    is_central = (idx == int(subfind["group_firstsub"][group_idx]))
    position_label = "central" if is_central else "satellite"
    # Convert radii to physical kpc for output
    r200_phys     = float(subfind["group_r200"][group_idx]) * a / h
    halfrad_phys  = subfind["subhalo_halfrad"][idx] * a / h  # (6,) physical kpc

    return {
        "subhalo_idx":     idx,
        "match_dist_kpc":  min_dist_phys,
        "group_idx":       group_idx,
        "R200_kpc":        r200_phys,
        "M200_Msun":       float(subfind["group_m200"][group_idx]),
        "SubhaloPos":      subfind["subhalo_pos"][idx],         # (3,) comoving kpc/h
        "SubhaloOffset":   subfind["subhalo_off"][idx],
        "SubhaloLen":      subfind["subhalo_len"][idx],
        "SubhaloMassType": subfind["subhalo_mass_type"][idx],   # (6,) Msun, all types
        "SubhaloHalfRad":  halfrad_phys,                        # (6,) physical kpc
        "Position": position_label,
    }


# ============================================================
# PROCESS ONE SNAPSHOT
# ============================================================

# Large read-only inputs, set in extract_galaxy_properties before the workers are forked, so that
# they are shared with the workers instead of being copied to them with every task.
SHARED = {}


def process_snapshot(args):
    """Extract the hosts of a list of mergers that all belong to one snapshot."""
    snap, galaxies, snap_base = args
    sinks, bh_time = SHARED["sinks"], SHARED["bh_time"]
    mergers_by_id, formation = SHARED["mergers_by_id"], SHARED["formation"]

    logging.info(f"[Snapshot {snap}] Loading snapshot for {len(galaxies)} mergers...")
    gas       = SnapshotCells(snap_base, snap, 0, extra=("SneTracerField",))
    dm        = SnapshotCells(snap_base, snap, 1)
    snapstars = SnapshotStars(snap_base, snap, bh_time)
    lowres    = load_lowres_dm(snap_base, snap)
    subfind   = load_subfind(snap, snap_base)
    if subfind is None:
        logging.warning(f"[Snapshot {snap}] No Subfind data available - using the aperture for every host")

    results = {}

    # One entry per merger: mergers that share a host are separate binaries, so they are not merged
    for g in galaxies:

        galID = g["GalaxyID"]
        z     = g["Redshift"]
        center_code = np.array(g["Center"], float)   # BH position, comoving ckpc/h

        # ---- BH masses: the merger entry of this BH ----
        BH_id = g["PrimaryID"]
        if BH_id not in sinks:
            logging.warning(f"[Snapshot {snap}] BH id {BH_id} not found in sinks. Skipping galaxy {galID}.")
            continue
        matched_merger = next((m for m in mergers_by_id[BH_id] if abs(m["Time"] - g["MergerTime"]) < 1e-6), None)
        assert matched_merger is not None, \
            f"BH {BH_id}: no merger found with Time={g['MergerTime']} - upstream data error"
        BH_PrimaryMass = matched_merger["M1"]
        BH_RemnantMass = matched_merger["M1"] + matched_merger["M2"]

        # ---- Distance to the nearest low-resolution DM particle (the generator drops hosts that
        #      are not well inside the high-resolution region) ----
        lowres_dist = nearest_distance_kpc(lowres, center_code, snapstars.box, snapstars.kpc)

        # ---- 1 kpc aperture around the BH: gas metallicity (all hosts) and gas/DM masses ----
        ap   = gas.sphere(center_code, R_PROP_KPC)
        Mgas = float(ap["mass"].sum())
        if Mgas > 0:
            Zarr = compute_metallicity(gas.extra["SneTracerField"][ap["idx"]], gas.mass[ap["idx"]])
            Zmw  = float((Zarr * ap["mass"]).sum() / Mgas)
            Zmin = float(np.nanmin(Zarr))
            Zmax = float(np.nanmax(Zarr))
        else:
            Zmw = Zmin = Zmax = np.nan
        Mdm = float(dm.sphere(center_code, R_PROP_KPC)["mass"].sum())

        # ---- Subfind host: closest subhalo within 0.5 kpc that has dark matter and stars.
        #      Zero-DM subhalos are bound gas/star clumps, not the host. ----
        match = match_bh_to_subhalo(center_code, subfind) if subfind is not None else None
        Position   = match["Position"] if match is not None else "satellite"
        match_dist = match["match_dist_kpc"] if match is not None else np.nan
        stars = None
        if match is not None and match_dist <= MAX_SUBFIND_OFFSET_KPC and match["SubhaloMassType"][1] > 0:
            bound = snapstars.bound(match["SubhaloOffset"], match["SubhaloLen"],
                                    match["SubhaloPos"], match["SubhaloMassType"])
            if len(bound["mass"]) > 0:
                stars = bound
        UsedSubfindValues = stars is not None

        if UsedSubfindValues:
            Mgas, Mdm = float(match["SubhaloMassType"][0]), float(match["SubhaloMassType"][1])
            host_center = match["SubhaloPos"]
        else:
            stars = snapstars.sphere(center_code, R_PROP_KPC)
            host_center = center_code

        # ---- Everything stellar comes from the one star list ----
        Mstar = float(stars["mass"].sum())
        R50   = half_mass_radius(stars)
        v2    = compute_v2_fields(gas, host_center, R50, stars)
        StellarMassFormed = (np.nan if formation is None
                             else stellar_mass_formed(stars["ids"], stars["mass"], snap, formation))

        # ---- Save ----
        results[galID] = {
            "GalaxyID": galID,
            "Snapshot": snap,
            "Redshift": z,
            "Center_code": center_code.tolist(),
            "BHRemnantMass": BH_RemnantMass,
            "BHPrimaryMass": BH_PrimaryMass,
            "GasMass": Mgas,
            "HaloMass": Mdm,
            "StellarMass": Mstar,
            "GasMetallicity_MW": Zmw,
            "GasMetallicity_Min": Zmin,
            "GasMetallicity_Max": Zmax,
            "R50_kpc": R50,
            "Position": Position,
            "UsedSubfindValues": UsedSubfindValues,
            "MatchDist_kpc": match_dist,                             # BH to subhalo centre
            "NStarParticles": len(stars["mass"]),
            "LowResDM_dist_kpc": lowres_dist,                        # BH to nearest low-res DM particle
            "StellarDensity_VolR50": v2["StellarDensity_VolR50"],   # Msun kpc^-3, proper
            "GasDensity_VolR50": v2["GasDensity_VolR50"],           # cm^-3, proper
            "VoverSigma_R50": v2["VoverSigma_R50"],
            "SersicIndex": v2["SersicIndex"],
            "StellarMassFormed": StellarMassFormed,                  # Msun
        }
        print(f"[Snapshot {snap}] galaxy {galID}: {'Subfind ' + Position if UsedSubfindValues else 'aperture'}  "
              f"M*={Mstar:.3e} N*={len(stars['mass'])} Mgas={Mgas:.3e} Mdm={Mdm:.3e} R50={R50:.3g} kpc  "
              f"low-res DM at {lowres_dist:.2f} kpc", flush=True)

    return results

# ============================================================
# MASTER FUNCTION
# ============================================================

def extract_galaxy_properties(
        snap_base, base,
        galaxies_file=GALAXIES_FILE,
        sinks_file=SINKS_FILE,
        outfile=OUTFILE
    ):

    logging.info("Loading sinks...")
    from DataReader import Reader
    R = Reader(base)
    sinks = R.pickle_reader(sinks_file)["data"]
    merger_file = base+MERGERS_FILE
    galaxies_file = base+galaxies_file
    with open(merger_file, "rb") as f:
        mergers = pickle.load(f)
    from collections import defaultdict
    mergers_by_id = defaultdict(list)
    for m in mergers:
        mergers_by_id[m["SinkID"]].append(m)
    # ------------------------------------------------------------
    # Diagnostics: Inspect sink contents
    # ------------------------------------------------------------
    print("\n=== SINK SUMMARY ===")
    num_sinks = len(sinks)
    print(f"Total number of sinks: {num_sinks}")

    from collections import Counter
    sink_types = Counter(sd["meta"]["Type"] for sd in sinks.values())
    print("Sink types and counts:", sink_types)

    a_z10 = 1.0 / (1.0 + 10.0)
    MBHs_at_z10 = [
        sid for sid, sd in sinks.items()
        if sd["meta"]["Type"] == "MBH" and
        any(t >= 0.0908 for t in sd["evolution"].keys())
    ]
    print(f"Number of MBH sinks that exist at z=10: {len(MBHs_at_z10)}")

    h = 0.67
    MBH_masses = []
    for sid, sd in sinks.items():
        if sd["meta"]["Type"] != "MBH":
            continue
        evo = sd["evolution"]
        times = sorted(evo.keys(), key=lambda x: abs(x - a_z10))
        t_closest = times[0]
        mass_code = evo[t_closest]["StellarMass"]
        MBH_masses.append(mass_code * 1e10 / h)

    if MBH_masses:
        print(f"Most massive MBH mass at z=10: {max(MBH_masses):.3e} Msun")
    else:
        print("No MBH masses could be extracted at z=10.")
    print("=== END SINK SUMMARY ===\n")

    # ------------------------------------------------------------
    logging.info("Loading galaxy list...")
    with open(galaxies_file, "rb") as f:
        galaxies = pickle.load(f)

    # Star formation-time lookup for HostGalaxyStellarMassFormed (NaN if not built yet)
    formation_path = base + FORMATION_FILE
    if os.path.exists(formation_path):
        with np.load(formation_path) as t:
            formation = {k: t[k] for k in t.files}
        logging.info(f"Loaded {formation_path}: {len(formation['snapshots'])} snapshots, "
                     f"{len(formation['known_ids'])} known stars")
    else:
        formation = None
        logging.warning(f"{formation_path} not found - StellarMassFormed will be NaN "
                        "(run build_star_formation_table.py first)")

    SHARED.update(sinks=sinks, bh_time=bh_times(sinks), mergers_by_id=mergers_by_id, formation=formation)

    # Each task is up to HOSTS_PER_TASK mergers of one snapshot, so a snapshot is loaded once per task
    by_snap = defaultdict(list)
    for g in galaxies:
        by_snap[g["Snapshot"]].append(g)
    tasks = [(snap, gs[i:i + HOSTS_PER_TASK], snap_base)
             for snap, gs in sorted(by_snap.items()) for i in range(0, len(gs), HOSTS_PER_TASK)]

    if DEBUG:
        logging.info(f"DEBUG MODE: running serially on first {DEBUG_NTASKS} tasks")
        results_list = [process_snapshot(task) for task in tasks[:DEBUG_NTASKS]]
    else:
        workers = min(N_WORKERS, len(tasks))
        logging.info(f"Using {workers} workers for {len(galaxies)} mergers in {len(tasks)} tasks")
        with mp.get_context("fork").Pool(workers) as pool:      # fork: workers share SHARED
            results_list = []
            for r in pool.imap_unordered(process_snapshot, tasks):
                results_list.append(r)
                logging.info(f"PROGRESS {len(results_list)}/{len(tasks)} tasks done")

    results = {}
    for r in results_list:
        results.update(r)
    results = dict(sorted(results.items()))

    with open(outfile, "wb") as f:
        pickle.dump(results, f)

    logging.info(f"Saved {len(results)} galaxies → {outfile}")

    # ---- Plots ----
    BH       = np.array([v["BHPrimaryMass"] for v in results.values()])
    Z        = np.array([v["GasMetallicity_MW"] for v in results.values()])
    Mstar = np.array([v["StellarMass"] for v in results.values()])


    mask = (BH > 0) & (Z > 0) & (Mstar > 0) & np.isfinite(BH) & np.isfinite(Z) & np.isfinite(Mstar)


    # BH vs Metallicity
    plt.figure(figsize=(8,6))
    plt.hexbin(Z[mask], BH[mask], gridsize=30, cmap='viridis',
               xscale='log', yscale='log', bins='log')
    plt.colorbar(label='log10(counts)')
    plt.xlabel(r"Mass-Weighted Gas Metallicity [$Z/Z_\odot$]")
    plt.ylabel(r"BH Primary Mass [$M_\odot$]")
    plt.tight_layout()
    plt.savefig("BHMass_vs_Metallicity.png")
    logging.info("Saved BHMass_vs_Metallicity.png")

    # BH vs Stellar Mass — aperture vs Subfind comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].hexbin(Mstar[mask], BH[mask], gridsize=30, cmap='viridis',
                   xscale='log', yscale='log', bins='log')
    axes[0].set_xlabel(r"Stellar Mass [$M_\odot$]")
    axes[0].set_ylabel(r"BH Primary Mass [$M_\odot$]")
    plt.tight_layout()
    plt.savefig("BHMass_vs_StellarMass_comparison.png")
    logging.info("Saved BHMass_vs_StellarMass_comparison.png")

  

    return results

# ============================================================
def run_extraction(snap_base, region, feedback):
    """Run the extraction for one region/feedback and leave the output pickle in its run directory.
    Called by the __main__ block below (with the constants at the top) and by MergerPipeline.py."""
    import shutil

    run_dir = "./%s_%s/" % (region, feedback)
    # Fail early on a typo or an unset value, rather than deep into the run
    if feedback not in ("FullFeedback", "WeakFeedback", "NoFeedback"):
        raise ValueError("feedback must be FullFeedback, WeakFeedback or NoFeedback, got '%s'" % feedback)
    if region not in ("Rarepeak", "Normal1", "Normal2"):
        raise ValueError("region must be Rarepeak, Normal1 or Normal2, got '%s'" % region)
    if not snap_base or not os.path.isdir(snap_base):
        raise ValueError("snap_base '%s' is not a directory" % snap_base)
    if not os.path.isdir(run_dir):
        raise ValueError("Run directory %s not found - run from the directory that contains it" % run_dir)

    outfile = OUTFILE_DEBUG if DEBUG else OUTFILE
    logging.info("RUN CONFIG: SNAP_BASE=%s  FEEDBACK=%s  REGION=%s  RUN_DIR=%s  DEBUG=%s" % (snap_base, feedback, region, run_dir, DEBUG))
    logging.info("RUN CONFIG: sinks=%s  mergers=%s  galaxies=%s  output=%s" % (SINKS_FILE, MERGERS_FILE, GALAXIES_FILE, outfile))

    extract_galaxy_properties(snap_base, run_dir, outfile=outfile)

    # extract_galaxy_properties writes the pickle in the cwd; move it into the run directory
    shutil.move(outfile, os.path.join(run_dir, outfile))


if __name__ == "__main__":
    run_extraction(SNAP_BASE, REGION, FEEDBACK)
