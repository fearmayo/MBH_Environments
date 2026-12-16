# MBH Environments merger catalogue - handoff notes (updated 16 Dec 2026)

Anything not yet verified is marked UNVERIFIED.

## Goal
LISA AstroWG merger catalogue shared by the Romulus, SEEDZ, L-Galaxies and Ketju groups: one entry per
MBH merger, with the binary masses and the properties of the host galaxy. Merging systems only for now;
mass-matched non-merging galaxies are a later phase. Repo: fearmayo/MBH_Environments on GitHub.

SEEDZ has 9 simulations (Normal1, Normal2, Rarepeak x NoFeedback, WeakFeedback, FullFeedback) and gives
3 catalogues, one per feedback model, each combining the three regions.

## Current state (16 Dec 2026)
- The code produces all 13 fields, and the pipeline has run for all 9 simulations (16 Dec, 4.3 hours,
  log in `SEEDZ/Code/pipeline_20261216.log`). All three catalogues pass validation:

  | | NoFeedback | WeakFeedback | FullFeedback |
  |---|---|---|---|
  | Mergers found | 5966 | 1233 | 134 |
  | Mergers in catalogue | 4111 | 800 | 27 |

- The runs stop at different redshifts, so merger counts cannot be compared directly between models.

## Files
| File | What it does |
|---|---|
| `MBHEnvCatalogGenerator.py` | Generic template for all groups, V2.0. Validates on fake data. `_V1.py` is the old one. |
| `PlotCatalogueContents.py` | `python PlotCatalogueContents.py <catalogue.hdf5>`. Writes `Catalogue_BHMass_V1Fields.png` and `Catalogue_BHMass_V2Fields.png`, every field against BH remnant mass. |
| `SEEDZ/Code/MergerPipeline.py` | Runs everything. All settings are hardcoded at the top (no command-line options): `RUNS`, `EXTRACT_ONLY`, `CATALOGUES`, `STEPS`, `FULL_SINK_REBUILD`. |
| `SEEDZ/Code/extract_mergers.py` | Finds mergers (jumps in MergerMass) in the sink log. |
| `SEEDZ/Code/build_star_formation_table.py` | Mass formed by every star in the 10/100 Myr window, per snapshot. |
| `SEEDZ/Code/extract_galaxy_properties_parallel.py` | Host properties -> `<Region>_<Feedback>/galaxy_properties.pkl`. |
| `SEEDZ/Code/catalogue_v2_fields.py` | Particle reading and the R50, density, V/sigma, Sersic and mass-formed calculations. |
| `SEEDZ/Code/MBHEnvCatalogGenerator_SEEDZ.py` | Pickles -> validated `MBH_Environment_Catalog_SEEDZ_<Feedback>.hdf5`, copied to `SEEDZ/Catalogues/`. Applies the host cuts. |

Only run one pipeline at a time: the extraction writes `galaxy_properties.pkl` in the working directory
before moving it. Files a step replaces are first moved to `<run>/old_<timestamp>/`.

## Agreed catalogue definitions (authoritative, from John, 1 Dec 2026)
General rules: all quantities are for the host galaxy at the epoch of the merger (or just after).
Use NaN for any binary where a quantity cannot be computed.

V1.0 fields
1. `HostGalaxyStellarMass`: stellar mass of the host. M_sun.
2. `HostGalaxyHaloMass`: dark matter mass of the host (sub)halo. Not the total mass, and not M200 of a parent group. M_sun.
3. `HostGalaxyMetallicity`: mass-weighted gas metallicity. Z/Z_sun.
4. `HostGalaxyR50`: half-mass radius. Proper kpc.
5. `HostGalaxyRedshift`: redshift of the host measurement.
6. `HostGalaxyPosition`: exactly "central" or "satellite".

V2.0 additional fields
7. `HostGalaxyGasFraction`: M_gas / (M_gas + M_star). Replaces baryon fraction.
8. `HostGalaxyStellarDensityR50`: volume-averaged stellar density within R50, M_star(<R50) / (4/3 pi R50^3). M_sun kpc^-3, proper.
9. `HostGalaxyGasDensityR50`: volume-averaged gas number density within R50, M_gas(<R50) / (4/3 pi R50^3) / (mu m_p), mu = 1.22. cm^-3, proper.
10. `HostGalaxyVoverSigmaR50`: for stars within R50, mass-weighted rotational velocity about the stellar angular-momentum axis divided by the 1D velocity dispersion of the residual velocities (3D dispersion / sqrt(3)).
11. `HostGalaxySersicIndex`: Sersic n from a fit to the stellar surface density profile. NaN if the fit fails or there are too few particles.
12. `HostGalaxyStellarMassFormed`: stellar mass formed in the last X Myr before the host epoch; X = 10 Myr if z > 10, 100 Myr if z <= 10. Count the stars in HostGalaxyStellarMass whose formation time is in the window, using their initial mass. 0 is valid. If a model only provides an SFR averaged over the window, use SFR x X. M_sun. Replaces the whole SFH history (the "SFR" HDF5 group goes).
13. `HostGalaxyTotalMass`: DM + gas + stars for the same object (used for consistency checks). M_sun.

Note for the group: if R50 is a 3D stellar half-mass radius, M_star(<R50) = M_star / 2 by definition, so the stellar density is derivable from two existing columns. The definitions should also say whether R50 is 3D or projected.

## How SEEDZ computes them
- **Host.** The Subfind subhalo whose centre is within 0.5 kpc of the MBH, if it has dark matter and stars.
  Its bound gas, DM and stars are used and distances are measured from the subhalo centre. Otherwise
  (`UsedSubfindValues` False) everything within 1 kpc of the MBH.
- **Stars.** PartType4 plus PartType5 sinks that are still stars at the snapshot. A PopIII star that dies
  changes from Type 0 to Type 3 in the sink log and is excluded from then on. One star list is used for the
  stellar mass, R50, densities, V/sigma, Sersic index and mass formed.
- **Bound stars** are read by position: snapshots are stored in Subfind order. The code checks each
  subhalo's star and sink mass against Subfind and stops if they differ.
- **Metallicity** is mass-weighted over the gas within 1 kpc of the MBH, for every host.
- **R50** is the 3D half-mass radius (NaN below 5 stars). Stars have a maximum softening of 47 pc, so R50
  values near or below ~0.1 kpc are not resolved.
- **V/sigma**: NaN below 10 stars within R50. **Sersic**: projected along z, out to 5 R50, NaN below 500
  stars, if the fit fails, or if n ends on a bound (0.2, 10). Galaxies with a compact core plus very
  extended stars fail the fit even with many stars.
- **Mass formed**: PopII sinks keep growing after they are created, so this is the mass each star particle
  GAINED in the window, ignoring later mass loss. It can therefore slightly exceed the stellar mass.
- **Cuts, applied by the generator (no rerun needed to change them):** hosts with a low-resolution DM
  particle within 5 kpc of the MBH (`LOWRES_EXCLUSION_KPC`), stellar mass below 1e4 Msun
  (`MIN_STELLAR_MASS`) or DM mass below 1e7 Msun (`MIN_HALO_MASS`, ~1000 particles) are left out.
  The DM cut removes 322 NoFeedback mergers, all in satellites whose sizes are near the softening length. They stay in the pickles.

## Bugs fixed on 16 Dec 2026
1. **Primary BH masses (also in V1.0).** The code took the pre-merger mass as the remnant and then subtracted
   the secondary, so primary and remnant were too low by the secondary mass (78 primaries <= 0). The August
   catalogue `MBH_Environment_Catalog_SEEDZ.hdf5` has this error (5 of 350 primaries negative). If it was
   shared, it needs replacing. The primary is now always the heavier BH (78 of 5966 pairs are swapped), and
   the validators reject masses <= 0.
2. **Satellite stellar masses.** Active stars were summed over the parent group's R200, so 760 of 1434
   satellites were more than 2x too massive.
3. **Low-resolution hosts.** 1528 of 5966 NoFeedback mergers (Normal1 766, Normal2 648, Rarepeak 114) are in
   or next to low-resolution material. This includes every BH above 1e9 Msun.
4. **BHs counted as stars** (dead PopIII sinks).

## Open items
- FullFeedback has only 27 mergers: 104 of 134 have low-resolution DM within 1 kpc of the MBH (none between
  1 and 10 kpc, so loosening the 5 kpc cut to 1 kpc recovers nothing). All 59 excluded
  MBHs also FORMED within 0.6 kpc of low-resolution DM (the kept ones: > 17 kpc), and the logged positions
  match the snapshots to 15 pc. Conclusion: the cut is right. Open question for the simulation side: should
  MBHs be allowed to form there at all?
- Each merger is its own entry, so one galaxy can appear many times (5966 NoFeedback mergers, 2353 BHs).
- Tell the groups the halo-mass, total-mass and mass-formed definitions; state that R50 is 3D;
  L-Galaxies may need guidance on "total mass" for a SAM.
- `nohup.out` is tracked by git and is now 256 MB, over GitHub's 100 MB limit: do not commit it.

## Settled
- Metadata: `Reference` is "N/A", `MaxRedshift` 20, `SpatialResolution` 5 pc/h comoving (John, 16 Dec 2026).
  Mergers above z = 20 are kept (59 NoFeedback, 20 WeakFeedback).
- SN feedback is thermal in all runs (John, 16 Dec 2026). Samples of `supernovas.txt` from the 7 runs that have
  one show only scheme 1 (thermal); Normal1 WeakFeedback and Rarepeak FullFeedback have no such log. The build
  flags in the snapshots (`SNE_PURE_MOMENTUM` etc.) differ between runs but do not reflect what was used.
- Committed straight to `main`; no separate branches.

## Group status (updated after the meeting of 30 Nov 2026)
- Version 1 of the catalogue is complete with plots. **Version 2.0 deadline: 1 February 2027.**
- v2.0 adds the new fields only. No extra parameters (ellipticity was suggested and declined).
- The Sersic index is the slowest field and needs high resolution.
- Definitions exist on GitHub, but the latest decisions (SFH as a single number, volume-average densities, gas fraction) still need to be pushed to the repo, the Google Doc and Mattermost. This is John's action.
- Jaelyn is starting an Overleaf document for the methods section. COLIBRE may be added once its resolution is checked.
- Possible hackathon at the consortium meeting in July, aiming for a paper draft by then.
