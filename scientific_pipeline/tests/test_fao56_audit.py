"""Expected deviations from FAO-56 found in Capitulo-1 audit #99.

The scenarios derive from the synthetic Uccle row used by the pipeline tests.
Expected values for modified scenarios follow FAO-56 chapters 3 and 4.
"""

import unittest

from siar_science.pipeline import calculate
from tests_support import dataset_fixture


class Fao56AuditExpectedFailures(unittest.TestCase):
    def setUp(self):
        self.dataset = dataset_fixture()
        self.row = self.dataset["rows"][0]
        self.dataset["rows"] = [self.row]
        self.dataset["stations"]["SYNTH"]["wind_height_m"] = 2

    def et0(self):
        result = calculate(self.dataset, methods=("pm",))
        return result["rows"][0]["ET0_FAO56"]

    @unittest.expectedFailure
    def test_e1_calm_wind_uses_fao_recommended_minimum(self):
        self.row["values"]["VelViento"] = 0.0
        # Chapter 3, missing wind data. Eq. 6 with u2 = 0.5 m/s
        # for this modified Uccle row gives 3.61 mm/day to 2 decimals.
        self.assertAlmostEqual(self.et0(), 3.61, delta=0.005)

    @unittest.expectedFailure
    def test_e2_wind_observed_at_10m_can_be_normalized(self):
        self.dataset["stations"]["SYNTH"]["wind_height_m"] = 10
        self.row["values"]["VelViento"] = 10 / 3.6
        # FAO-56 Example 18 uses Eq. 47. V1 currently stops at the height check.
        self.assertAlmostEqual(self.et0(), 3.88, delta=0.005)

    @unittest.expectedFailure
    def test_e5_actual_vapour_pressure_from_rhmax_alone(self):
        self.row["values"]["HumedadMin"] = None
        # Eq. 18 followed by Eqs. 39 and 6 for the modified Uccle row.
        result = self.et0()
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result, 4.20, delta=0.005)

    @unittest.expectedFailure
    def test_e5_actual_vapour_pressure_from_mean_humidity_alone(self):
        self.row["values"].update(HumedadMin=None, HumedadMax=None, HumedadMedia=73.5)
        # Eq. 19 followed by Eqs. 39 and 6 for the modified Uccle row.
        result = self.et0()
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result, 3.79, delta=0.005)
