#!/usr/bin/env python3
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")


# ---------------------------------------------------------
# Publication-quality Matplotlib styling
# ---------------------------------------------------------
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
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# FIELDS TO PLOT
# ============================================================

# Host-galaxy fields: (axis label, log x-axis?). One figure per catalogue version.
V1_FIELDS = {
    "HostGalaxyStellarMass":       (r"Stellar Mass [$\rm{M_\odot}$]", True),
    "HostGalaxyHaloMass":          (r"Halo (DM) Mass [$\rm{M_\odot}$]", True),
    "HostGalaxyMetallicity":       (r"Mass-Weighted Gas Metallicity [$\rm{Z/Z_\odot}$]", True),
    "HostGalaxyR50":               (r"$R_{50}$ [kpc]", True),
    "HostGalaxyRedshift":          ("Redshift", False),
    "HostGalaxyPosition":          ("Central / satellite", False),
}
V2_FIELDS = {
    "HostGalaxyGasFraction":       (r"Gas Fraction $M_{\rm gas}/(M_{\rm gas}+M_*)$", False),
    "HostGalaxyStellarDensityR50": (r"$\rho_*(<R_{50})$ [$\rm{M_\odot\,kpc^{-3}}$]", True),
    "HostGalaxyGasDensityR50":     (r"$n_{\rm gas}(<R_{50})$ [$\rm{cm^{-3}}$]", True),
    "HostGalaxyVoverSigmaR50":     (r"$V/\sigma$ at $R_{50}$", True),
    "HostGalaxySersicIndex":       ("Sersic index $n$", False),
    "HostGalaxyStellarMassFormed": (r"Stellar Mass Formed (10/100 Myr) [$\rm{M_\odot}$]", True),
    "HostGalaxyTotalMass":         (r"Total Mass [$\rm{M_\odot}$]", True),
}

# Values at or below this are not drawn (they are counted in the terminal output).
# Metallicity: simulations give pristine gas a tiny floor value (e.g. 1e-20), which would
# otherwise squash every real value into one corner of the panel.
# Stellar mass: below 1e4 Msun a host is only a handful of star particles, i.e. not resolved.
MIN_PLOTTED = {"HostGalaxyMetallicity": 1e-10, "HostGalaxyStellarMass": 1e4}

# Catalogues with fewer mergers than this are drawn as individual points instead of a density map.
MIN_MERGERS_HEXBIN = 200

BH_LABEL = r"BH Remnant Mass [$\rm{M_\odot}$]"


# ============================================================
# LOAD CATALOG
# ============================================================

def load_catalog(filename):
    """Returns the BH remnant mass (m1 + m2) and a dict of the host-galaxy fields in the file."""
    with h5py.File(filename, "r") as f:
        remnant = np.array(f["Binaries"]["PrimaryMass"]) + np.array(f["Binaries"]["SecondaryMass"])
        gal = f["HostGalaxy"]
        fields = {key: np.array(gal[key]) for key in (*V1_FIELDS, *V2_FIELDS) if key in gal}
    if "HostGalaxyPosition" in fields:
        fields["HostGalaxyPosition"] = np.array(
            [p.decode() if isinstance(p, bytes) else str(p) for p in fields["HostGalaxyPosition"]])
    return remnant, fields


# ============================================================
# PLOTTING
# ============================================================

def plot_position(ax, position, remnant, bh_ok):
    """Central/satellite is a label, not a number: show the BH mass distribution of each."""
    bins = np.logspace(np.log10(remnant[bh_ok].min()), np.log10(remnant[bh_ok].max()), 40)
    for label, colour in (("central", "#440154"), ("satellite", "#22a884")):
        m = bh_ok & (position == label)
        ax.hist(remnant[m], bins=bins, histtype="step", linewidth=2.5, color=colour,
                label=f"{label} ({int(m.sum())})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(BH_LABEL, fontsize=16)
    ax.set_ylabel("Mergers", fontsize=16)
    ax.legend(fontsize=13, frameon=False)


def make_figure(remnant, fields, field_info, outfile):
    """One panel per field of field_info present in the catalogue, against BH remnant mass.
    Each panel masks its own field separately (NaN = not computed for that binary)."""
    keys = [k for k in field_info if k in fields]
    if not keys:
        logging.info(f"No fields for {outfile} in this catalogue - skipping it")
        return

    bh_ok = np.isfinite(remnant) & (remnant > 0)
    ncol = 3
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7 * ncol, 5.5 * nrow), squeeze=False)

    for ax, key in zip(axes.flat, keys):
        label, logx = field_info[key]
        x = fields[key]
        if key == "HostGalaxyPosition":
            plot_position(ax, x, remnant, bh_ok)
            continue
        m = bh_ok & np.isfinite(x)
        n_nan = int((~np.isfinite(x)).sum())
        n_low = 0
        if logx:
            shown = x > MIN_PLOTTED.get(key, 0.0)
            n_low = int((m & ~shown).sum())
            m &= shown
        logging.info(f"{key}: plotted {int(m.sum())}, NaN {n_nan}"
                     + (f", below plotted range (not shown) {n_low}" if logx else ""))
        if m.sum() == 0:
            ax.text(0.5, 0.5, "no finite values", ha="center", va="center", transform=ax.transAxes)
        elif len(remnant) < MIN_MERGERS_HEXBIN:
            ax.scatter(x[m], remnant[m], s=70, color="#440154", alpha=0.6, linewidths=0)
            ax.set_xscale("log" if logx else "linear")
            ax.set_yscale("log")
        else:
            hb = ax.hexbin(x[m], remnant[m], gridsize=40, cmap='viridis',
                           xscale='log' if logx else 'linear', yscale='log', bins='log')
            # Mergers, not galaxies: a galaxy with several mergers is counted several times
            cb = fig.colorbar(hb, ax=ax, label='Mergers')
            cb.locator = LogLocator(subs=(1, 2, 5))
            cb.formatter = FuncFormatter(lambda v, _: f"{v:g}")
            cb.update_ticks()
            cb.ax.yaxis.set_minor_formatter(NullFormatter())
        if key == "HostGalaxyStellarMass":
            ax.set_xlim(left=MIN_PLOTTED[key])
        if key == "HostGalaxyRedshift":
            ax.invert_xaxis()              # time runs left to right
        ax.set_xlabel(label, fontsize=16)
        ax.set_ylabel(BH_LABEL, fontsize=16)

    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def plot_catalogue(filename):
    """Write the V1.0 and V2.0 figures for one catalogue into the current directory."""
    remnant, fields = load_catalog(filename)
    logging.info(f"Number of merger systems: {len(remnant)}")
    make_figure(remnant, fields, V1_FIELDS, "Catalogue_BHMass_V1Fields.png")
    make_figure(remnant, fields, V2_FIELDS, "Catalogue_BHMass_V2Fields.png")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Example plots of an MBH Environments catalogue.")
    parser.add_argument("filename", help="Catalogue HDF5 file")
    args = parser.parse_args()
    filename = args.filename

    print("Available Datasets:\n")
    with h5py.File(filename, 'r') as f:
        f.visit(print)
    print("\n")
    logging.info(f"Reading catalog: {filename}")
    plot_catalogue(filename)
