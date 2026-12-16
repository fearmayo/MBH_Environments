"""
build_star_formation_table.py - one-off step before extract_galaxy_properties_parallel.py.

For every snapshot that holds a merger host, works out how much stellar mass each star
particle formed in the HostGalaxyStellarMassFormed window before that snapshot
(10 Myr if z > 10, 100 Myr if z <= 10), and writes the result to
<Region>_<Feedback>/star_formation_table.npz, which the extraction reads.

Why a table: the window needs each star's formation history, which lives in
popii_particles.pkl (~8 GB) and sink_particle.pkl. Loading those in every worker is not
practical, so this script reads them once and keeps only the per-snapshot answer.

Definition (per star particle, PopII and PopIII sinks; MBHs excluded):
    PopII sinks keep forming stars after they are created, so "initial mass of stars
    formed in the window" is taken as the stellar mass the particle GAINED inside the
    window: the sum of the positive increments of its logged StellarMass, plus its whole
    first logged mass if it was created inside the window. Decreases (stellar mass loss)
    are ignored, so this is mass formed, not net change.
Stars in a host that are not in either sink log formed after the last log entry before
the snapshot; extraction counts their snapshot mass as formed in the window.

Usage (same RUN CONFIGURATION constants as the extraction script):
    python build_star_formation_table.py
"""
import glob
import pickle
import time

import h5py
import numpy as np

from catalogue_v2_fields import smf_window_myr
from extract_galaxy_properties_parallel import (SNAP_BASE, RUN_DIR, SINKS_FILE, GALAXIES_FILE,
                                                FORMATION_FILE)

POPII_FILE = "popii_particles.pkl"


def snapshot_header(snap_base, snap):
    with h5py.File(f"{snap_base}/snapdir_{snap:03d}/snap_{snap:03d}.0.hdf5", "r") as f:
        a = float(f["Header"].attrs["Time"])
        p = f["Parameters"].attrs
        return a, float(p["HubbleParam"]), float(p["Omega0"]), float(p["OmegaLambda"])


def window_start_a(a_snap, window_myr, h, Om, OL):
    """Scale factor at (cosmic time of a_snap) - window_myr, flat LCDM (matter + Lambda)."""
    from yt.utilities.cosmology import Cosmology
    co = Cosmology(hubble_constant=h, omega_matter=Om, omega_lambda=OL)
    t_now = co.t_from_z(1.0 / a_snap - 1.0).to("Myr")
    z0 = co.z_from_t(t_now - co.quan(window_myr, "Myr"))
    return 1.0 / (1.0 + float(z0))


def formed_between(times, masses, a_lo, a_hi):
    """
    Stellar mass formed by one particle in (a_lo, a_hi] for arrays of window edges.
    times sorted ascending; masses in Msun. F(a) = cumulative formed mass up to the last
    log entry with time <= a: first mass + positive increments.
    """
    inc = np.diff(masses, prepend=0.0)
    F = np.cumsum(np.clip(inc, 0.0, None))
    i_hi = np.searchsorted(times, a_hi, side="right") - 1
    i_lo = np.searchsorted(times, a_lo, side="right") - 1
    F_hi = np.where(i_hi >= 0, F[np.clip(i_hi, 0, None)], 0.0)
    F_lo = np.where(i_lo >= 0, F[np.clip(i_lo, 0, None)], 0.0)
    return F_hi - F_lo


def iter_histories(path, h, skip_types=("MBH",)):
    """Yield (id, times, masses_Msun) for each sink in a sink/PopII pickle."""
    with open(path, "rb") as f:
        data = pickle.load(f)["data"]
    for sid, sd in data.items():
        if sd["meta"]["Type"] in skip_types:
            continue
        ev = sd["evolution"]
        ts = np.array(sorted(ev))
        ms = np.array([ev[t]["StellarMass"] for t in ts], float) * 1e10 / h
        yield int(sid), ts, ms


def build(histories, snaps, a_snap, a_start):
    """histories: iterable of (id, times, masses). Returns the table dict."""
    S = len(snaps)
    all_ids, per_snap_ids, per_snap_formed = [], [[] for _ in range(S)], [[] for _ in range(S)]
    for sid, ts, ms in histories:
        all_ids.append(sid)
        if ts[0] > a_snap.max():
            continue
        formed = formed_between(ts, ms, a_start, a_snap)
        for j in np.nonzero(formed > 0)[0]:
            per_snap_ids[j].append(sid)
            per_snap_formed[j].append(formed[j])
    ids, formed, offsets = [], [], [0]
    for j in range(S):
        o = np.argsort(per_snap_ids[j])
        ids.append(np.asarray(per_snap_ids[j], np.int64)[o])
        formed.append(np.asarray(per_snap_formed[j], float)[o])
        offsets.append(offsets[-1] + len(o))
    return {
        "snapshots": np.asarray(snaps, int),
        "a_snap": a_snap,
        "a_window_start": a_start,
        "offsets": np.asarray(offsets, np.int64),
        "ids": np.concatenate(ids) if ids else np.zeros(0, np.int64),
        "formed": np.concatenate(formed) if formed else np.zeros(0),
        "known_ids": np.unique(np.asarray(all_ids, np.int64)),
    }


def build_table(snap_base, run_dir):
    """Build <run_dir>/star_formation_table.npz. Called by main() and by MergerPipeline.py."""
    t0 = time.time()
    with open(run_dir + GALAXIES_FILE, "rb") as f:
        galaxies = pickle.load(f)
    snaps = sorted({int(g["Snapshot"]) for g in galaxies})
    hdr = [snapshot_header(snap_base, s) for s in snaps]
    a_snap = np.array([x[0] for x in hdr])
    h, Om, OL = hdr[0][1:]
    windows = np.array([smf_window_myr(1.0 / a - 1.0) for a in a_snap])
    a_start = np.array([window_start_a(a, w, h, Om, OL) for a, w in zip(a_snap, windows)])
    print(f"{len(snaps)} merger snapshots, z = {1/a_snap.max()-1:.2f}..{1/a_snap.min()-1:.2f}")

    def all_histories():
        for name in (SINKS_FILE, POPII_FILE):
            t1 = time.time()
            print(f"Reading {run_dir + name} ...", flush=True)
            yield from iter_histories(run_dir + name, h)
            print(f"  done ({time.time() - t1:.0f}s)", flush=True)

    table = build(all_histories(), snaps, a_snap, a_start)
    table["window_myr"] = windows
    np.savez(run_dir + FORMATION_FILE, **table)
    n = np.diff(table["offsets"])
    print(f"Wrote {run_dir + FORMATION_FILE}: {len(table['known_ids'])} known stars, "
          f"{n.min()}-{n.max()} forming stars per snapshot ({time.time() - t0:.0f}s)")


def main():
    build_table(SNAP_BASE, RUN_DIR)


if __name__ == "__main__":
    main()
