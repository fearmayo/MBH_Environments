"""
catalogue_v2_fields.py - Catalogue v2.0 host-galaxy fields for SEEDZ, measured with the R50
written to the catalogue. Imported by extract_galaxy_properties_parallel.py.

    HostGalaxyStellarDensityR50 = M_star(<R50) / (4/3 pi R50^3)            [Msun kpc^-3, proper]
    HostGalaxyGasDensityR50     = M_gas(<R50)  / (4/3 pi R50^3) / (mu m_p)  [cm^-3, proper], mu = 1.22
    HostGalaxyVoverSigmaR50     = v_rot / sigma_1D for stars within R50
    HostGalaxySersicIndex       = Sersic n fitted to the projected stellar surface density
    HostGalaxyStellarMassFormed = stellar mass formed in the last 10 Myr (z > 10) or 100 Myr
                                  (z <= 10) by the host's star particles   [Msun]
                                  (see build_star_formation_table.py)

Every stellar quantity of a host (stellar mass, R50 and the fields above) uses ONE star list:
    Subfind hosts:  the stars bound to the subhalo, centred on the subhalo  (SnapshotStars.bound)
    aperture hosts: the stars within 1 kpc of the BH, centred on the BH     (SnapshotStars.sphere)
Stars are PartType4 plus the PartType5 sinks that are still stars at the snapshot (see bh_times).
Replaces r50_densities.py / seedz_shell_densities.py.
"""
import glob

import h5py
import numpy as np

# ---- Definitions (also recorded in the catalogue metadata) ----
GAS_MU = 1.22                    # mean molecular weight in n = rho / (mu m_p)
SMF_WINDOW_HIGHZ_MYR = 10.0      # window for HostGalaxyStellarMassFormed when z > SMF_Z_SPLIT
SMF_WINDOW_LOWZ_MYR = 100.0      # window when z <= SMF_Z_SPLIT
SMF_Z_SPLIT = 10.0

# ---- Resolution limits: fewer particles than this -> NaN ----
MIN_R50_STARS = 5                # stellar half-mass radius
MIN_STAR_PARTICLES = 1           # stellar density within R50
MIN_GAS_CELLS = 1                # gas density within R50
MIN_VSIGMA_PARTICLES = 10        # V/sigma within R50
MIN_SERSIC_PARTICLES = 500       # Sersic fit (stars within SERSIC_RMAX_R50 * R50)
SERSIC_RMAX_R50 = 5.0            # outer radius of the Sersic profile [units of R50]
SERSIC_NBINS = 10                # equal-number radial bins for the Sersic profile
SERSIC_N_BOUNDS = (0.2, 10.0)    # a fit that ends on a bound is treated as failed (NaN)

MSUN_G = 1.98847e33              # g
KPC_CM = 3.08568e21              # cm
M_P_G = 1.67262e-24              # g


# ============================================================
# Particle access
# ============================================================

def _rel(pos_kpc, center_kpc, box_kpc):
    """Positions relative to the centre with the minimum image (periodic box)."""
    d = np.asarray(pos_kpc, dtype=float).reshape(-1, 3) - np.asarray(center_kpc, dtype=float)
    box = np.asarray(box_kpc, dtype=float)
    return d - box * np.round(d / box)


def bh_times(sinks):
    """
    {sink id: scale factor from which the sink is a black hole, not a star}.
    The sink log gives a Type at every entry: 0 = PopIII star, 3 = BH. A PopIII star that dies
    switches from 0 to 3 (a ~5 Msun SN remnant, or a BH that can go on to accrete), but
    meta['Type'] keeps the type it was first seen with, so it must not be used to pick stars.
    Sinks absent from this dict (PopII, living PopIII) are stars.
    """
    out = {}
    for sid, sink in sinks.items():
        if sink["meta"]["Type"] != "PopIII":
            out[int(sid)] = 0.0
            continue
        t_bh = [t for t, e in sink["evolution"].items() if e["Type"] == 3]
        if t_bh:
            out[int(sid)] = min(t_bh)
    return out


def _files(pattern):
    return sorted(glob.glob(pattern), key=lambda f: int(f.split(".")[-2]))


class SnapshotStars:
    """All star particles of one snapshot (PartType4 + stellar PartType5), read once."""

    def __init__(self, snap_base, snap, bh_time):
        cols = {t: {"Coordinates": [], "Velocities": [], "Masses": [], "ParticleIDs": []} for t in (4, 5)}
        for fname in _files(f"{snap_base}/snapdir_{snap:03d}/snap_{snap:03d}.*.hdf5"):
            with h5py.File(fname, "r") as f:
                self.a = float(f["Header"].attrs["Time"])
                self.h = float(f["Parameters"].attrs["HubbleParam"])
                self.box = float(f["Header"].attrs["BoxSize"])
                for t in cols:
                    if f"PartType{t}" in f and "ParticleIDs" in f[f"PartType{t}"]:
                        for k in cols[t]:
                            cols[t][k].append(f[f"PartType{t}"][k][:])
        self.kpc = self.a / self.h                      # code length -> proper kpc
        self.p = {}
        for t, c in cols.items():
            n = sum(len(x) for x in c["ParticleIDs"])
            self.p[t] = {
                "pos": np.concatenate(c["Coordinates"]).astype(float) if n else np.zeros((0, 3)),
                "vel": np.concatenate(c["Velocities"]) * np.sqrt(self.a) if n else np.zeros((0, 3)),
                "mass": np.concatenate(c["Masses"]).astype(float) * 1e10 / self.h if n else np.zeros(0),
                "ids": np.concatenate(c["ParticleIDs"]).astype(np.int64) if n else np.zeros(0, np.int64),
            }
        self.p[4]["star"] = np.ones(len(self.p[4]["ids"]), bool)
        self.p[5]["star"] = np.array([self.a < bh_time.get(int(i), np.inf) for i in self.p[5]["ids"]], bool)

    def _make(self, sel, center_code):
        out = {k: np.concatenate([self.p[t][k][sel[t]] for t in (4, 5)]) for k in ("pos", "vel", "mass", "ids")}
        out["pos"] = _rel(out["pos"], center_code, self.box) * self.kpc
        out["r"] = np.linalg.norm(out["pos"], axis=1)
        return out

    def bound(self, offset, length, center_code, subhalo_mass):
        """Stars bound to a subhalo. Snapshot particles are stored in Subfind order, so a subhalo
        is the slice [offset, offset + length) of each particle type; the masses are checked
        against SubhaloMassType so a wrong ordering cannot go unnoticed."""
        sel = {}
        for t in (4, 5):
            s = slice(int(offset[t]), int(offset[t] + length[t]))
            m = self.p[t]["mass"][s].sum()
            if not np.isclose(m, subhalo_mass[t], rtol=1e-2, atol=1.0):
                raise RuntimeError(f"Subhalo PartType{t} mass {m:.4e} != Subfind {subhalo_mass[t]:.4e} Msun: "
                                   "snapshot is not in Subfind order")
            sel[t] = np.arange(s.start, s.stop)[self.p[t]["star"][s]]
        return self._make(sel, center_code)

    def sphere(self, center_code, radius_kpc):
        """Stars within radius_kpc (proper) of center_code."""
        sel = {}
        for t in (4, 5):
            r = np.linalg.norm(_rel(self.p[t]["pos"], center_code, self.box), axis=1) * self.kpc
            sel[t] = np.nonzero((r < radius_kpc) & self.p[t]["star"])[0]
        return self._make(sel, center_code)


class SnapshotCells:
    """Positions and masses of one particle type (0 = gas, 1 = high-res DM) of a snapshot, read once.
    `extra` names further datasets to keep, e.g. SneTracerField for the gas metallicity."""

    def __init__(self, snap_base, snap, ptype, extra=()):
        pos, mass, ext = [], [], {k: [] for k in extra}
        for fname in _files(f"{snap_base}/snapdir_{snap:03d}/snap_{snap:03d}.*.hdf5"):
            with h5py.File(fname, "r") as f:
                a, h = float(f["Header"].attrs["Time"]), float(f["Parameters"].attrs["HubbleParam"])
                self.box = float(f["Header"].attrs["BoxSize"])
                name = f"PartType{ptype}"
                if name not in f or "Coordinates" not in f[name]:
                    continue
                g = f[name]
                pos.append(g["Coordinates"][:])
                # particle types with one fixed mass have no Masses dataset, only the header MassTable
                mass.append(g["Masses"][:] if "Masses" in g
                            else np.full(len(pos[-1]), f["Header"].attrs["MassTable"][ptype]))
                for k in extra:
                    ext[k].append(g[k][:])
        self.kpc = a / h                                # code length -> proper kpc
        self.msun = 1e10 / h                            # code mass -> Msun
        self.pos = np.concatenate(pos) if pos else np.zeros((0, 3))
        self.mass = np.concatenate(mass) if mass else np.zeros(0)
        self.extra = {k: np.concatenate(v) if v else np.zeros(0) for k, v in ext.items()}

    def sphere(self, center_code, radius_kpc):
        """Particles whose centre is within radius_kpc (proper): dict with r (kpc), mass (Msun), idx."""
        rad = radius_kpc / self.kpc
        idx = None
        for ax in range(3):                             # cut to the enclosing cube first (fast)
            d = np.abs((self.pos[:, ax] if idx is None else self.pos[idx, ax]) - center_code[ax])
            near = np.nonzero(np.minimum(d, self.box - d) < rad)[0]
            idx = near if idx is None else idx[near]
        r = np.linalg.norm(_rel(self.pos[idx], center_code, self.box), axis=1) * self.kpc
        keep = r < radius_kpc
        idx = idx[keep]
        return {"r": r[keep], "mass": self.mass[idx] * self.msun, "idx": idx}


def load_lowres_dm(snap_base, snap):
    """Positions (code units) of all low-resolution DM particles (PartType2/3) in the snapshot."""
    return np.concatenate([SnapshotCells(snap_base, snap, t).pos for t in (2, 3)]).astype(np.float32)


def nearest_distance_kpc(pos_code, center_code, box_code, kpc_per_code):
    if len(pos_code) == 0:
        return np.inf
    d = np.abs(pos_code - np.asarray(center_code, np.float32))
    d = np.minimum(d, box_code - d)
    return float(np.sqrt((d * d).sum(axis=1).min()) * kpc_per_code)


# ============================================================
# Half-mass radius
# ============================================================

def half_mass_radius(stars):
    """3D stellar half-mass radius [proper kpc] about the host centre; NaN if < MIN_R50_STARS stars."""
    if len(stars["r"]) < MIN_R50_STARS:
        return np.nan
    o = np.argsort(stars["r"])
    cum = np.cumsum(stars["mass"][o])
    return float(stars["r"][o][np.searchsorted(cum, cum[-1] / 2)])


# ============================================================
# Densities within R50
# ============================================================

def mass_density_to_number_density(rho_Msun_kpc3, mu=GAS_MU):
    """Msun kpc^-3 -> cm^-3 for n = rho / (mu m_p)."""
    return rho_Msun_kpc3 * MSUN_G / KPC_CM**3 / (mu * M_P_G)


def r50_densities(stars, gas, R50_kpc):
    volume = 4.0 / 3.0 * np.pi * R50_kpc**3
    s = stars["r"] <= R50_kpc          # R50 is the radius of a star, so include that star
    g = gas["r"] < R50_kpc
    rho_star = stars["mass"][s].sum() / volume if s.sum() >= MIN_STAR_PARTICLES else np.nan
    n_gas = (mass_density_to_number_density(gas["mass"][g].sum() / volume)
             if g.sum() >= MIN_GAS_CELLS else np.nan)
    return float(rho_star), float(n_gas)


# ============================================================
# V/sigma within R50
# ============================================================

def v_over_sigma(pos, vel, mass, min_particles=MIN_VSIGMA_PARTICLES):
    """
    pos, vel relative to the galaxy centre (any consistent units; the ratio is unit-free).
    v_rot = mass-weighted mean azimuthal velocity about the stellar angular-momentum axis;
    sigma = 1D dispersion of the residual velocities (3D dispersion / sqrt(3)).
    """
    pos = np.asarray(pos, float).reshape(-1, 3)
    vel = np.asarray(vel, float).reshape(-1, 3)
    m = np.asarray(mass, float).reshape(-1)
    if len(m) < min_particles or m.sum() <= 0:
        return np.nan
    w = m / m.sum()
    v = vel - (w[:, None] * vel).sum(axis=0)          # remove bulk motion
    L = (m[:, None] * np.cross(pos, v)).sum(axis=0)
    if np.linalg.norm(L) == 0:
        return np.nan
    n = L / np.linalg.norm(L)
    R_perp = pos - (pos @ n)[:, None] * n
    Rn = np.linalg.norm(R_perp, axis=1)
    ok = Rn > 0
    phi_hat = np.zeros_like(pos)
    phi_hat[ok] = np.cross(n, R_perp[ok] / Rn[ok, None])
    v_phi = np.einsum("ij,ij->i", v, phi_hat)
    v_rot = (w * v_phi).sum()
    res = v - v_rot * phi_hat
    res -= (w[:, None] * res).sum(axis=0)
    sigma_1d = np.sqrt((w * np.einsum("ij,ij->i", res, res)).sum() / 3.0)
    if sigma_1d <= 0:
        return np.nan
    return float(abs(v_rot) / sigma_1d)


# ============================================================
# Sersic index
# ============================================================

def _b_n(n):
    """Ciotti & Bertin (1999) approximation, Sigma(R_e) encloses half the light."""
    return 2.0 * n - 1.0 / 3.0 + 4.0 / (405.0 * n) + 46.0 / (25515.0 * n**2)


def _sersic(R, log_sigma_e, R_e, n):
    return 10.0**log_sigma_e * np.exp(-_b_n(n) * ((R / R_e) ** (1.0 / n) - 1.0))


def _annulus_grid(r_lo, r_hi, k=64):
    """Radii at the area mid-points of k equal-area sub-annuli; their mean of Sigma is the
    annulus average of Sigma (so the model is compared with the binned data like for like)."""
    f = (np.arange(k) + 0.5) / k
    return np.sqrt(r_lo[:, None]**2 + f[None, :] * (r_hi[:, None]**2 - r_lo[:, None]**2))


def sersic_index(pos, mass, R50_kpc, axis=2,
                 min_particles=MIN_SERSIC_PARTICLES, nbins=SERSIC_NBINS):
    """
    Sersic n from a fit to the stellar surface density, projected along a box axis
    (default z), out to SERSIC_RMAX_R50 * R50. Equal-number radial bins; log Sigma is
    fitted with Poisson weights, comparing
    annulus-averaged model and data. NaN if too few particles, the fit fails, or n ends on a bound.
    """
    from scipy.optimize import curve_fit
    pos = np.asarray(pos, float).reshape(-1, 3)
    m = np.asarray(mass, float).reshape(-1)
    Rproj = np.linalg.norm(np.delete(pos, axis, axis=1), axis=1)
    keep = Rproj < SERSIC_RMAX_R50 * R50_kpc
    Rproj, m = Rproj[keep], m[keep]
    if len(m) < min_particles:
        return np.nan

    order = np.argsort(Rproj)
    Rproj, m = Rproj[order], m[order]
    edges_idx = np.linspace(0, len(m), nbins + 1).astype(int)
    r_lo, r_hi, log_sig, err = [], [], [], []
    for i0, i1 in zip(edges_idx[:-1], edges_idx[1:]):
        if i1 - i0 < 2:
            continue
        lo_ = 0.0 if i0 == 0 else 0.5 * (Rproj[i0 - 1] + Rproj[i0])
        hi_ = Rproj[i1 - 1] if i1 == len(m) else 0.5 * (Rproj[i1 - 1] + Rproj[i1])
        area = np.pi * (hi_**2 - lo_**2)
        if area <= 0:
            continue
        r_lo.append(lo_); r_hi.append(hi_)
        log_sig.append(np.log10(m[i0:i1].sum() / area))
        err.append(1.0 / np.sqrt(i1 - i0) / np.log(10.0))
    if len(log_sig) < 4:
        return np.nan
    r_lo, r_hi, log_sig, err = map(np.asarray, (r_lo, r_hi, log_sig, err))
    grid = _annulus_grid(r_lo, r_hi)

    def model(_, log_sigma_e, R_e, n):          # log10 of the annulus-averaged Sigma
        return np.log10(_sersic(grid, log_sigma_e, R_e, n).mean(axis=1))

    lo, hi = SERSIC_N_BOUNDS
    r_mid = np.sqrt(0.5 * (r_lo**2 + r_hi**2))
    p0 = [np.interp(R50_kpc, r_mid, log_sig), R50_kpc, 1.0]
    bounds = ([-np.inf, 1e-4 * R50_kpc, lo], [np.inf, 10.0 * SERSIC_RMAX_R50 * R50_kpc, hi])
    try:
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            popt, _ = curve_fit(model, r_mid, log_sig, p0=p0, sigma=err,
                                bounds=bounds, maxfev=5000)
    except Exception:
        return np.nan
    n = popt[2]
    if not np.isfinite(n) or np.isclose(n, lo, rtol=1e-3) or np.isclose(n, hi, rtol=1e-3):
        return np.nan
    return float(n)


# ============================================================
# Stellar mass formed in the last 10 / 100 Myr
# ============================================================

def smf_window_myr(z):
    return SMF_WINDOW_HIGHZ_MYR if z > SMF_Z_SPLIT else SMF_WINDOW_LOWZ_MYR


def stellar_mass_formed(star_ids, star_mass, snap, table):
    """
    Stellar mass [Msun] formed in the window before snapshot `snap` by the given star
    particles (the stars counted in the host stellar mass). `table` is the dict read from
    star_formation_table.npz (build_star_formation_table.py). Stars absent from the sink
    logs formed after the last log entry, i.e. inside the window: their snapshot mass is
    counted. Returns NaN if the snapshot is not in the table; 0 is a valid result.
    """
    j = np.nonzero(table["snapshots"] == snap)[0]
    if len(j) == 0:
        return np.nan
    j = j[0]
    ids = np.asarray(star_ids, dtype=np.int64)
    mass = np.asarray(star_mass, dtype=float)
    if ids.size == 0:
        return 0.0
    s_ids = table["ids"][table["offsets"][j]:table["offsets"][j + 1]]
    s_formed = table["formed"][table["offsets"][j]:table["offsets"][j + 1]]
    total = 0.0
    if s_ids.size:
        idx = np.clip(np.searchsorted(s_ids, ids), 0, s_ids.size - 1)
        hit = s_ids[idx] == ids
        total += s_formed[idx[hit]].sum()
    unknown = ~np.isin(ids, table["known_ids"])
    total += mass[unknown].sum()
    return float(total)


# ============================================================
# Everything for one host
# ============================================================

def compute_v2_fields(cells, center_code, R50_kpc, stars):
    """
    Returns a dict with StellarDensity_VolR50, GasDensity_VolR50, VoverSigma_R50, SersicIndex
    (all NaN when R50 is not valid). `cells` is the gas SnapshotCells; `stars` is
    the host's star list, relative to center_code.
    StellarMassFormed is computed separately by the caller.
    """
    out = {k: np.nan for k in ("StellarDensity_VolR50", "GasDensity_VolR50",
                               "VoverSigma_R50", "SersicIndex")}
    if np.isfinite(R50_kpc) and R50_kpc > 0:
        gas = cells.sphere(center_code, R50_kpc)
        out["StellarDensity_VolR50"], out["GasDensity_VolR50"] = r50_densities(stars, gas, R50_kpc)
        inside = stars["r"] <= R50_kpc
        out["VoverSigma_R50"] = v_over_sigma(stars["pos"][inside], stars["vel"][inside],
                                             stars["mass"][inside])
        near = stars["r"] < SERSIC_RMAX_R50 * R50_kpc
        out["SersicIndex"] = sersic_index(stars["pos"][near], stars["mass"][near], R50_kpc)
    return out
