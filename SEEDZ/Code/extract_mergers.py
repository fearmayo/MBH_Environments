import numpy as np
from DataReader import Reader
from Utilities import DataUtilities, Constants

CS = Constants()
DU = DataUtilities()

class MergerExtractor:
    def __init__(self, base):
        self.base = base
        self.reader = Reader(base)
        self.sinks = self.reader.pickle_reader("sink_particle.pkl")["data"]

    def extract_mergers(self):
        catalog = []

        for ID, sink in self.sinks.items():
            evo = sink["evolution"]
            times = np.array(sorted(evo.keys()))

            MergerMass = np.array([evo[t]["MergerMass"] for t in times])
            StellarMass = np.array([evo[t]["StellarMass"] for t in times])

            # Identify positive jumps = mergers
            deltas = np.diff(MergerMass)
            idx = np.where(deltas > 0)[0]


            #deltas[j] = MergerMass[j+1] - MergerMass[j], so the merger happens between log
            #entries j and j+1: StellarMass[j] is still the pre-merger (primary) mass.
            #The jump in MergerMass is the secondary mass (guaranteed by merger algorithm in the code)
            #StellarMass[j+1] is not used for the remnant because it also includes gas accreted
            #between the two entries.
            for j in idx:
                PrimaryMass = StellarMass[j]
                SecondaryMass = deltas[j]
                RemnantMass = PrimaryMass + SecondaryMass
                #A fast-growing BH can be logged below the mass it had at the merger itself, which would
                #make the primary the lighter one. Primary is always the heavier BH in the catalogue.
                if PrimaryMass < SecondaryMass:
                    PrimaryMass, SecondaryMass = SecondaryMass, PrimaryMass
                entry = {
                    "SinkID": ID,
                    "Time": times[j],
                    "Redshift": 1/times[j] - 1,
                    "M1": PrimaryMass * 1e10 / CS.hubble_parameter,
                    "M2": SecondaryMass * 1e10 / CS.hubble_parameter,
                    "Mr": RemnantMass * 1e10 / CS.hubble_parameter,
                }
                catalog.append(entry)

        return catalog
