# MBH_Environments
This repository holds code for generating and analysing catalogues for the MBH Environments project

## Making a V2.0 catalogue for your simulation
1. Copy `MBHEnvCatalogGenerator.py` to `MBHEnvCatalogGenerator_<YourSimulation>.py`.
2. Edit PART A only: set `SIMULATION`, fill in the `metadata`, and replace the fake data in
   `get_binary_information()` with your own. Its docstring defines every field and its units.
   Use `np.nan` for any binary where a quantity cannot be computed.
3. Run it: `python MBHEnvCatalogGenerator_<YourSimulation>.py`. It writes the HDF5 file and validates it.
4. Plot it: `python PlotCatalogueContents.py <your catalogue>.hdf5`. This makes one figure of the V1.0 fields
   and one of the V2.0 fields, all against the BH remnant mass.

Unedited, the script makes a catalogue of 1000 fake binaries, which is a quick way to check your setup.
Needs Python 3 with numpy, h5py and matplotlib. The SEEDZ version is in `SEEDZ/Code`.
