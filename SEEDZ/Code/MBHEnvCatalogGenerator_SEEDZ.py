"""LISA AstroWG - MBH Environments - Catalog generation script - v2.0


#V2.0 introduced 7 new host-galaxy fields
#Gas fraction
#Stellar density within R50 (volume average)
#Gas density within R50 (volume average)
#V/sigma at R50
#Sersic index
#Stellar mass formed in the last 10/100 Myr
#Total mass (DM + gas + stars)

This script used the script written by Matteo Bonetti & Luke Zoltan Kelley as a blueprint. 

Catalog v1.0 is primarily meant to collect data from datasets on
(i) the environments surrounding MBH (numerical) mergers


Authors
-------
- Matteo Bonetti : matteo.bonetti@unimib.it
- Luke Zoltan Kelley : lzkelley@berkeley.edu
- John Regan: john.regan@mu.ie

- Structure
-------
This script has four main parts:
    - part A [MODIFY]       : functions that need input from users to collect information about the specific models.
                            Please carefully read the docstring of the function 'input_data()' that you find below.
    - part B [DO NOT MODIFY]: data structure for the hdf5 file
    - part C [DO NOT MODIFY]: functions to produce and validate hdf5 files. 
    - part D [DO NOT MODIFY]: main routine.

----
- Validation
    - Make sure numbers of elements all match
    - Even when not doing units checks, make sure values are sane (e.g. all positive, nonzero; etc) - DONE
    - Make sure HostGalaxyPosition only contains 'central' or 'satellite'  (Optional)
    - New (as of V2.0) host-galaxy fields (gas fraction, densities within R50, V/sigma, Sersic index,
      stellar mass formed, total mass): if present they are checked for shape, dtype and sane ranges.
      NaN is allowed in these fields and means "not computed for this binary", as was the standard in V1.0 and before.

---
- Simple usage:

python3 MBHEnvCatalogGenerator_SEEDZ.py <NoFeedback|WeakFeedback|FullFeedback>

Run from SEEDZ/Code (reads <Region>_<Feedback>/galaxy_properties.pkl written by
extract_galaxy_properties_parallel.py) for all three regions. Writes
MBH_Environment_Catalog_SEEDZ_<Feedback>.hdf5,
validates it, then copies it to ../Catalogues/.

"""
############################################################################################
############################################################################################
############################################################################################
############################################################################################
############################################################################################

# relevant packages, DO NOT REMOVE THEM
import argparse
import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import h5py
import numpy as np
import sys
import pickle
import glob

__VERSION__ = '2.0' # catalog version
DEBUG = False
np.random.seed(5)

############################################################################################
############################################################################################
############################################################################################
#### PART A: CHANGES NEEDED FROM USERS #####################################################
############################################################################################
############################################################################################
############################################################################################

# You'll need to change this to the name of your simulation / model
SIMULATION = "SEEDZ"

def input_data(feedback):
    '''
    Collect the metadata and the binary / host-galaxy arrays for one SEEDZ feedback model.
    Returns: 2 dictionaries -> metadata, mbhenv
    '''
    metadata = {
        # ---- Header data - identifying information for the dataset
        # REQUIRED
        'SimulationName': SIMULATION,
        'SimulationVersion': 'HighRes',
        'ModelType': 'Hydro',
        'Version': __VERSION__,
        'Date': str(datetime.datetime.now()),
        'Contributor': ["John Regan", "Daxal Mehta", "Lewis Prole"],
        'Email': ["john.regan@mu.ie"],
        'Principal': ["John Regan"],
        'Reference': ["DOI1", "DOI2"],
        # OPTIONAL:
        'Website': ["None"],

        # ---- Model parameters - metadata specification for simulation(s) used to construct catalog
        # REQUIRED
        'HubbleConstant': 67.4, #km s^-1 Mpc^-1
        'OmegaMatter': 0.315,
        'OmegaLambda': 0.685,
        'BoxSize': 1e0, # cMpc h^-1
        'MinBHSeedMass': 5e3, #M_sun
        'MinRedshift': 10,
        'MaxRedshift': 20,
        'StellarMassResolution': 1e3, # M_sun
        'DarkMatterMassResolution': 1e4, # M_sun
        'SpatialResolution': 5, # h^-1 pc (comoving)
        # OPTIONAL:
        'MinimumDarkMatterHaloMass': 1e5, # M_sun
        'GasMassResolution': 1e2, # M_sun

        # ---- Definitions behind the V2.0 host-galaxy fields (agreed values)
        'GasMeanMolecularWeight': 1.22,               # mu in n = rho / (mu m_p) for HostGalaxyGasDensityR50
        'StellarMassFormedWindowHighZ': 10.0,         # window X [Myr] for HostGalaxyStellarMassFormed when z > split
        'StellarMassFormedWindowLowZ': 100.0,         # window X [Myr] when z <= split
        'StellarMassFormedWindowRedshiftSplit': 10.0, # the redshift split between the two windows

        # ---- Free-text descriptions
        'MergerCriteria': (
            "Two MBHs merge once their accretion radii overlap and they are gravitationally bound. Mergers "
            "are instantaneous: no delay is added for the unresolved inspiral. Recoil kicks are not included."),
        'Comments': (
            "Seeding is based on a mass-flux prescription and includes both heavy and light seeds. MBH "
            "dynamics include dynamical friction. Supernova feedback is thermal and the same in all SEEDZ runs. "
            "Each entry is one merger, so a galaxy that hosts several mergers appears several times."),
        'HostDefinition': (
            "Host = the Subfind subhalo within 0.5 kpc of the MBH, if it has dark matter and stars: bound "
            "gas, DM and stars, centred on the subhalo. Otherwise everything within 1 kpc of the MBH. Stars "
            "are PopII and living PopIII particles; PopIII remnants and BHs are excluded. R50 is the 3D "
            "half-mass radius of those stars. Hosts with low-resolution DM within "
            f"{LOWRES_EXCLUSION_KPC:g} kpc of the MBH, or with stellar mass below {MIN_STELLAR_MASS:g} M_sun or "
            f"DM mass below {MIN_HALO_MASS:g} M_sun, are excluded from the catalogue."),
        'VoverSigmaDefinition': (
            "Host stars within R50 of the host centre (see HostDefinition). Bulk velocity removed; "
            "v_rot = mass-weighted mean azimuthal velocity about the stellar angular-momentum axis; "
            "sigma = 1D dispersion of the residual velocities (3D / sqrt(3)). NaN if < 10 star particles."),
        'SersicFitDescription': (
            "Stellar surface density projected along the box z-axis around the host centre, out to 5 R50, "
            "in 10 equal-number radial bins; log Sigma fitted with Poisson weights against the annulus-"
            "averaged Sersic profile (Ciotti & Bertin b_n). NaN if < 500 star particles, the fit fails, "
            "or n ends on a bound (0.2, 10)."),
    }

    mbhenv = get_binary_information(metadata, feedback)

    return metadata, mbhenv

############################################################################################

# Hosts with a low-resolution DM particle closer than this to the MBH are outside, or at the edge of,
# the high-resolution region and are left out of the catalogue. Most of the excluded hosts have one
# within 0.1 kpc, i.e. inside the galaxy, and most of the others are > 10 kpc away.
LOWRES_EXCLUSION_KPC = 5.0

# Hosts with less stellar mass than this are only a handful of star particles: not resolved, left out.
MIN_STELLAR_MASS = 1e4   # Msun

# Hosts with less dark matter than this (~1000 particles) are not resolved as galaxies: in NoFeedback they
# are all satellites, with a median R50 close to the softening length. Left out.
MIN_HALO_MASS = 1e7      # Msun


def _get(g, key):
    """Pickle value as float, NaN if the key is absent (field not yet computed in that pickle)."""
    v = g.get(key, np.nan)
    return np.nan if v is None else float(v)


def get_binary_information(metadata, feedback):
    '''
    Load MBH binary and host galaxy information from the extraction pickles
    (<Region>_<Feedback>/galaxy_properties.pkl) and fill the catalog structure.
    See the generic MBHEnvCatalogGenerator.py for the definition of every field.

    Pickle keys used:
        BHPrimaryMass, BHRemnantMass, Redshift, StellarMass, GasMass, HaloMass (= DM mass),
        GasMetallicity_MW, R50_kpc, Position                       (V1.0 + gas fraction/total mass)
        StellarDensity_VolR50, GasDensity_VolR50                    (volume averages within R50)
        StellarMassFormed                                           (10/100 Myr window)
        VoverSigma_R50, SersicIndex
        LowResDM_dist_kpc                                           (used to exclude hosts)
    Missing V2.0 keys give NaN. The older shell-density keys StellarDensity_R50 /
    GasDensity_R50 are deliberately NOT used: they are not the agreed definition.
    '''
    import os

    regions = ["Normal1", "Normal2", "Rarepeak"]
    if feedback not in ("NoFeedback", "WeakFeedback", "FullFeedback"):
        raise ValueError("feedback must be NoFeedback, WeakFeedback or FullFeedback, got %s" % feedback)
    candidates = ["%s_%s/galaxy_properties.pkl" % (r, feedback) for r in regions]

    files = []
    for f in candidates:
        if os.path.exists(f):
            files.append(f)
        else:
            print(f"[WARN] Skipping missing file: {f}")
    print("Reading files: ", files)
    galaxyresults = {}
    for galfile in files:
        with open(galfile, "rb") as f:
            data = pickle.load(f)
        missing = [k for k, v in data.items() if "Position" not in v]
        if missing:
            raise KeyError(f"{galfile}: {len(missing)} galaxies have no 'Position' - "
                           "this pickle predates the central/satellite logic, rerun the extraction")
        if any("LowResDM_dist_kpc" not in v for v in data.values()):
            raise KeyError(f"{galfile} has no 'LowResDM_dist_kpc' - it predates the low-resolution "
                           "check and the bound-star fix, rerun the extraction")
        highres = {k: v for k, v in data.items() if v["LowResDM_dist_kpc"] >= LOWRES_EXCLUSION_KPC}
        stars = {k: v for k, v in highres.items() if v["StellarMass"] >= MIN_STELLAR_MASS}
        clean = {k: v for k, v in stars.items() if v["HaloMass"] >= MIN_HALO_MASS}
        max_id = max(galaxyresults.keys()) if galaxyresults else 0
        for k, v in clean.items():
            galaxyresults[max_id + k + 1] = v
        print(f"Loaded {galfile}: {len(clean)} of {len(data)} galaxies kept; excluded "
              f"{len(data) - len(highres)} (low-resolution DM within {LOWRES_EXCLUSION_KPC:g} kpc), "
              f"{len(highres) - len(stars)} (stellar mass < {MIN_STELLAR_MASS:g} Msun) and "
              f"{len(stars) - len(clean)} (DM mass < {MIN_HALO_MASS:g} Msun)")

    galaxy_ids = sorted(galaxyresults.keys())
    N = len(galaxy_ids)
    print("N = ", N)

    Vbox = metadata["BoxSize"]**3

    PrimaryMass   = np.zeros(N)
    SecondaryMass = np.full(N, np.nan)
    Redshift      = np.zeros(N)
    Separation    = np.full(N, np.nan)   # not provided
    NumberDensity = np.full(N, 1.0 / Vbox)

    mstar   = np.zeros(N)
    mgas    = np.zeros(N)
    mhalo   = np.zeros(N)
    metal   = np.zeros(N)
    R50     = np.zeros(N)
    zgal    = np.zeros(N)
    galpos  = np.array(["satellite"] * N, dtype=object)
    rho_star = np.full(N, np.nan)
    n_gas    = np.full(N, np.nan)
    vsig     = np.full(N, np.nan)
    sersic   = np.full(N, np.nan)
    sm_formed = np.full(N, np.nan)

    for i, gid in enumerate(galaxy_ids):
        g = galaxyresults[gid]

        # Binary properties
        PrimaryMass[i]   = g["BHPrimaryMass"]
        SecondaryMass[i] = g["BHRemnantMass"] - g["BHPrimaryMass"]
        Redshift[i]      = g["Redshift"]

        # Host galaxy
        mstar[i]  = g["StellarMass"]
        mgas[i]   = g["GasMass"]
        mhalo[i]  = g["HaloMass"]          # DM mass of the subhalo (or within 1 kpc, aperture branch)
        metal[i]  = g["GasMetallicity_MW"]
        R50[i]    = g["R50_kpc"]
        zgal[i]   = g["Redshift"]
        galpos[i] = g["Position"]

        rho_star[i]  = _get(g, "StellarDensity_VolR50")
        n_gas[i]     = _get(g, "GasDensity_VolR50")
        vsig[i]      = _get(g, "VoverSigma_R50")
        sersic[i]    = _get(g, "SersicIndex")
        sm_formed[i] = _get(g, "StellarMassFormed")

    with np.errstate(invalid="ignore", divide="ignore"):
        gas_fraction = np.where(mgas + mstar > 0, mgas / (mgas + mstar), np.nan)
    total_mass = mhalo + mgas + mstar

    print("Redshift Range = (%1.1f, %1.1f)" % (Redshift.min(), Redshift.max()))
    metadata["NumberBinaries"] = N

    mbhenv = {
        "BlackHoles": {
            "GalaxyID": np.array(galaxy_ids),
            "PrimaryMass": PrimaryMass,
            "SecondaryMass": SecondaryMass,
            "Redshift": Redshift,
            "Separation": Separation,
            "NumberDensity": NumberDensity,
        },
        "HostGalaxy": {
            "GalaxyID": np.array(galaxy_ids),
            "HostGalaxyStellarMass": mstar,
            "HostGalaxyHaloMass": mhalo,
            "HostGalaxyMetallicity": metal,
            "HostGalaxyR50": R50,
            "HostGalaxyRedshift": zgal,
            "HostGalaxyPosition": galpos,
            # V2.0 fields (NaN = not computed yet)
            "HostGalaxyGasFraction": gas_fraction,
            "HostGalaxyStellarDensityR50": rho_star,
            "HostGalaxyGasDensityR50": n_gas,
            "HostGalaxyVoverSigmaR50": vsig,
            "HostGalaxySersicIndex": sersic,
            "HostGalaxyStellarMassFormed": sm_formed,
            "HostGalaxyTotalMass": total_mass,
        }
    }

    return mbhenv

############################################################################################
#### PART B/C: HDF5 WRITING AND VALIDATION - DO NOT MODIFY #################################
############################################################################################

# V2.0 host-galaxy fields and the range of finite values each is allowed to take.
# field: (lower bound, upper bound, is the lower bound strict?)
OPTIONAL_GAL_FIELDS = {
    "HostGalaxyGasFraction":       (0.0, 1.0,    False),
    "HostGalaxyStellarDensityR50": (0.0, np.inf, True),
    "HostGalaxyGasDensityR50":     (0.0, np.inf, True),
    "HostGalaxyVoverSigmaR50":     (0.0, np.inf, False),
    "HostGalaxySersicIndex":       (0.0, np.inf, True),
    "HostGalaxyStellarMassFormed": (0.0, np.inf, False),   # 0 is valid
    "HostGalaxyTotalMass":         (0.0, np.inf, True),
}


def _prepare_for_hdf5(key, arr):
    """
    Convert an input array into something h5py can store safely.

      - scalars are rejected (every field must have one entry per binary)
      - None entries become np.nan
      - string arrays become fixed-width byte strings whose width is computed from the
        longest entry, so no string is ever truncated
    """
    arr_np = np.array(arr)

    if arr_np.ndim == 0:
        raise ValueError(
            f"Field '{key}' is a scalar. Every field must be an array with one entry per binary."
        )

    # ---------- FIX 1: Replace None with np.nan ----------
    if arr_np.dtype == object:
        arr_np = np.array([np.nan if x is None else x for x in arr_np])

    # ---------- FIX 2: Convert remaining object strings ----------
    if arr_np.dtype == object:
        if all(isinstance(x, str) for x in arr_np):
            max_len = max(len(x) for x in arr_np)
            arr_np = arr_np.astype(f'S{max_len}')
        else:
            raise TypeError(f"Cannot store field '{key}' with mixed dtype object.")

    # ---------- FIX 3: Convert Unicode strings ----------
    if arr_np.dtype.kind == 'U':  # Unicode dtype <U...
        arr_np = arr_np.astype('S')

    return arr_np


def write_catalog_hdf5(filename, metadata, mbhenv):
    """
    Write the MBH environment catalog to an HDF5 file.

    Parameters
    ----------
    filename : str
    metadata : dict
    mbhenv : dict with structure:
        mbhenv["BlackHoles"][field] = array
        mbhenv["HostGalaxy"][field] = array
    """

    with h5py.File(filename, "w") as f:

        # ----------------------------------------------------
        # Metadata group
        # ----------------------------------------------------
        gmeta = f.create_group("Metadata")
        for key, value in metadata.items():
            # store strings as fixed-length UTF-8
            if isinstance(value, str):
                gmeta.attrs[key] = np.bytes_(value)
            elif isinstance(value, list):
                if all(isinstance(v, str) for v in value):
                    # convert lists-of-strings to variable-length strings
                    gmeta.attrs[key] = [np.bytes_(v) for v in value]
                else:
                    gmeta.attrs[key] = np.array(value)
            else:
                gmeta.attrs[key] = value

        # ----------------------------------------------------
        # Black hole binary information
        # ----------------------------------------------------
        gbh = f.create_group("Binaries")
        for key, arr in mbhenv["BlackHoles"].items():
            gbh.create_dataset(key, data=_prepare_for_hdf5(key, arr),
                               compression="gzip")

        # ----------------------------------------------------
        # Host galaxy information (robust string handling)
        # ----------------------------------------------------
        ggal = f.create_group("HostGalaxy")
        for key, arr in mbhenv["HostGalaxy"].items():
            ggal.create_dataset(key, data=_prepare_for_hdf5(key, arr),
                                compression="gzip")

    print(f"[✓] Wrote catalog to {filename}")


def _check_numeric_dataset(name, arr, lo=0.0, hi=np.inf, strict=False):
    """Shared checks for optional numeric datasets. NaN is allowed, inf is not."""
    if arr.dtype.kind not in "fiu":
        raise TypeError(f"[Validator] {name} must be numeric, found dtype {arr.dtype}")
    if np.isinf(arr).any():
        raise ValueError(f"[Validator] {name} contains inf")
    finite = arr[np.isfinite(arr)]
    too_low = (finite <= lo) if strict else (finite < lo)
    outside = too_low | (finite > hi)
    if outside.any():
        raise ValueError(
            f"[Validator] {name} has {int(outside.sum())} values outside the allowed range "
            f"({'>' if strict else '>='} {lo}" + (f", <= {hi}" if np.isfinite(hi) else "") + ")"
        )
    return finite.size


def validate_catalog(filename):
    """
    Validate the HDF5 catalog written by write_catalog_hdf5().
    Ensures:
      - Required groups exist
      - Required datasets exist
      - Arrays have consistent lengths
      - No invalid dtypes (e.g. object)
      - HostGalaxyPosition only contains 'central' or 'satellite'
      - No NaNs in required fields
      - Optional fields, when present, have the right shape, dtype and sane values
    """

    required_groups = ["Metadata", "Binaries", "HostGalaxy"]

    required_bh_fields = [
        "GalaxyID",
        "PrimaryMass",
        "SecondaryMass",
        "Redshift",
        "Separation",
        "NumberDensity",
    ]

    required_gal_fields = [
        "GalaxyID",
        "HostGalaxyStellarMass",
        "HostGalaxyHaloMass",
        "HostGalaxyMetallicity",
        "HostGalaxyR50",
        "HostGalaxyRedshift",
        "HostGalaxyPosition",
    ]

    print("\n[Validator] Validating catalog:", filename)

    with h5py.File(filename, "r") as f:

        # ---- Check groups exist ----
        for g in required_groups:
            if g not in f:
                raise ValueError(f"[Validator] Missing group: {g}")
        print("[Validator] Groups OK")

        # ---- Check binary fields ----
        bh = f["Binaries"]
        for key in required_bh_fields:
            if key not in bh:
                raise ValueError(f"[Validator] Missing Binaries/{key}")
        print("[Validator] Binaries fields OK")

        # ---- Check host galaxy fields ----
        gal = f["HostGalaxy"]
        for key in required_gal_fields:
            if key not in gal:
                raise ValueError(f"[Validator] Missing HostGalaxy/{key}")
        print("[Validator] HostGalaxy fields OK")

        # ---- Check array lengths match ----
        N = len(bh["GalaxyID"])
        for key in required_bh_fields:
            if len(bh[key]) != N:
                raise ValueError(f"[Validator] Binaries/{key} wrong length")

        for key in required_gal_fields:
            if len(gal[key]) != N:
                raise ValueError(f"[Validator] HostGalaxy/{key} wrong length")
        print("[Validator] Field lengths OK (N = %d)" % N)

        # ---- Check no object dtypes ----
        for group, keys in [("Binaries", required_bh_fields),
                            ("HostGalaxy", required_gal_fields)]:
            for key in keys:
                arr = f[group][key][:]
                if arr.dtype == object:
                    raise TypeError(f"[Validator] {group}/{key} has object dtype")

        print("[Validator] Datatypes OK")

        # ---- Check HostGalaxyPosition labels ----
        labels = {p.decode("utf-8") if isinstance(p, bytes) else str(p)
                  for p in gal["HostGalaxyPosition"][:]}
        bad = sorted(labels - {"central", "satellite"})
        if bad:
            raise ValueError(
                f"[Validator] HostGalaxyPosition must be 'central' or 'satellite', found: {bad}"
            )
        print("[Validator] HostGalaxyPosition labels OK")

        # ---- Check no NaNs in required numeric fields ----
        numeric_bh_fields = ["PrimaryMass", "Redshift", "NumberDensity"]
        numeric_gal_fields = ["HostGalaxyStellarMass", "HostGalaxyHaloMass",
                              "HostGalaxyMetallicity"]

        for key in numeric_bh_fields:
            if np.isnan(bh[key][:]).any():
                raise ValueError(f"[Validator] NaNs in Binaries/{key}")

        for key in numeric_gal_fields:
            if np.isnan(gal[key][:]).any():
                raise ValueError(f"[Validator] NaNs in HostGalaxy/{key}")

        print("[Validator] No NaNs in required fields")

        # ---- BH masses must be > 0 (a NaN secondary mass is allowed) ----
        for key in ("PrimaryMass", "SecondaryMass"):
            _check_numeric_dataset(f"Binaries/{key}", bh[key][:], lo=0.0, strict=True)
        print("[Validator] BH masses OK")

        # ---- R50: NaN allowed (e.g. too few star particles), finite values must be > 0 ----
        n_finite = _check_numeric_dataset("HostGalaxy/HostGalaxyR50", gal["HostGalaxyR50"][:],
                                          lo=0.0, strict=True)
        print(f"[Validator] HostGalaxyR50 OK ({n_finite}/{N} finite; NaN = not computable)")

        # ---- V2.0 host galaxy fields (NaN allowed = not computed) ----
        for key, (lo, hi, strict) in OPTIONAL_GAL_FIELDS.items():
            if key not in gal:
                print(f"[Validator] Optional HostGalaxy/{key} not provided")
                continue
            arr = gal[key][:]
            if arr.ndim != 1 or len(arr) != N:
                raise ValueError(f"[Validator] HostGalaxy/{key} must be 1D with length {N}")
            n_finite = _check_numeric_dataset(f"HostGalaxy/{key}", arr, lo=lo, hi=hi, strict=strict)
            print(f"[Validator] Optional HostGalaxy/{key} OK ({n_finite}/{N} finite)")

        # ---- Consistency check (warning only): total mass should not be below DM + stars ----
        if "HostGalaxyTotalMass" in gal:
            mtot = gal["HostGalaxyTotalMass"][:]
            floor = gal["HostGalaxyHaloMass"][:] + gal["HostGalaxyStellarMass"][:]
            ok = np.isfinite(mtot)
            n_low = int((mtot[ok] < 0.99 * floor[ok]).sum())
            if n_low:
                print(f"[Validator] WARNING: {n_low} binaries have HostGalaxyTotalMass < "
                      "HostGalaxyHaloMass + HostGalaxyStellarMass (check they refer to the same object)")

    print("[Validator] ✓ Catalog validation PASSED\n")

############################################################################################
#### PART D: MAIN ROUTINE ##################################################################
############################################################################################

def make_catalogue(feedback):
    """Write, validate and copy the catalogue for one feedback model. Returns the filename.
    Called by main() and by MergerPipeline.py."""
    import shutil
    print("Generating MBH Environment Catalog for %s (%s)..." % (SIMULATION, feedback))

    metadata, mbhenv = input_data(feedback)

    filename = "MBH_Environment_Catalog_%s_%s.hdf5" % (SIMULATION, feedback)
    write_catalog_hdf5(filename, metadata, mbhenv)
    validate_catalog(filename)          # validate before copying it anywhere
    shutil.copy(filename, '../Catalogues/')
    print("[✓] Copied validated catalog to ../Catalogues/%s" % filename)
    return filename


def main():
    parser = argparse.ArgumentParser(description="Generate the SEEDZ MBH Environments catalog.")
    parser.add_argument("fb", choices=["NoFeedback", "WeakFeedback", "FullFeedback"],
                        help="Which AGN feedback prescription to extract")
    args = parser.parse_args()
    make_catalogue(args.fb)


if __name__ == "__main__":
    main()
