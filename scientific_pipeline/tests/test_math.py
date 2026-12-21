"""Independent examples: FAO-56 chapters 3 and 4 (1998).

https://www.fao.org/4/X0490E/x0490e07.htm
https://www.fao.org/4/X0490E/x0490e08.htm
Published rounded values use explicit rounding tolerances, not CSV regression.
"""

from datetime import date
import math
import unittest

from siar_science.solar import (
    clear_sky_radiation, daylight_hours, day_of_year,
    extraterrestrial_radiation, inverse_relative_distance,
    solar_declination, sunset_hour_angle,
)
from siar_science.penman_monteith import (
    actual_vapour_pressure, atmospheric_pressure, fao56_daily,
    mean_saturation_vapour_pressure, net_longwave_radiation, net_radiation,
    penman_monteith_et0, psychrometric_constant, saturation_vapour_pressure,
    saturation_vapour_pressure_slope, vapour_pressure_deficit,
)
from siar_science.hargreaves import hargreaves_samani


class ScientificMathTests(unittest.TestCase):
    def test_calendar_leap_year(self):
        self.assertEqual(day_of_year(date(2024, 2, 29)), 60)
        self.assertEqual(day_of_year(date(2024, 12, 31)), 366)
        self.assertEqual(day_of_year(date(2023, 12, 31)), 365)

    def test_fao_example_8_and_9_geometry(self):
        self.assertAlmostEqual(inverse_relative_distance(246), 0.985, delta=0.0005)
        self.assertAlmostEqual(solar_declination(246), 0.120, delta=0.0005)
        self.assertAlmostEqual(sunset_hour_angle(-20, 246), 1.527, delta=0.001)
        self.assertAlmostEqual(extraterrestrial_radiation(-20, 246), 32.2, delta=0.05)
        self.assertAlmostEqual(daylight_hours(-20, 246), 11.7, delta=0.05)

    def test_polar_extension(self):
        self.assertEqual(extraterrestrial_radiation(90, 355), 0)
        self.assertEqual(daylight_hours(90, 172), 24)
        self.assertTrue(math.isfinite(extraterrestrial_radiation(90, 172)))

    def test_fao_example_2_atmosphere(self):
        self.assertAlmostEqual(atmospheric_pressure(1800), 81.8, delta=0.05)
        self.assertAlmostEqual(psychrometric_constant(atmospheric_pressure(1800)), 0.054, delta=0.0005)
        self.assertEqual(psychrometric_constant(100), 0.0665)

    def test_fao_example_3_saturation(self):
        self.assertAlmostEqual(saturation_vapour_pressure(24.5), 3.075, delta=0.001)
        self.assertAlmostEqual(saturation_vapour_pressure(15), 1.705, delta=0.001)
        self.assertAlmostEqual(mean_saturation_vapour_pressure(15, 24.5), 2.39, delta=0.005)
        self.assertGreater(mean_saturation_vapour_pressure(15, 24.5), saturation_vapour_pressure(19.75))

    def test_fao_examples_5_and_6_vapour(self):
        ea = actual_vapour_pressure(18, 25, 54, 82)
        es = mean_saturation_vapour_pressure(18, 25)
        self.assertAlmostEqual(ea, 1.70, delta=0.005)
        self.assertAlmostEqual(vapour_pressure_deficit(es, ea), 0.91, delta=0.005)

    def test_fao_examples_11_and_12_radiation(self):
        # Example 10 gives 22°54'S = -22.90° for Rio. Example 11
        # uses Rso = 0.75 * Ra (Eq. 36, equivalent to Eq. 37 at sea level).
        ra = extraterrestrial_radiation(-22.90, 135)
        daylight = daylight_hours(-22.90, 135)
        rs = (0.25 + 0.50 * (220 / 31) / daylight) * ra
        rso = clear_sky_radiation(ra, 0)
        rnl = net_longwave_radiation(19.1, 25.1, 2.1, rs, rso)
        rn = net_radiation(19.1, 25.1, 2.1, rs, rso)
        # Radiation values in Examples 10–12 are printed to 0.1 MJ/m²/day.
        for quantity, actual, printed in (
            ("Ra", ra, 25.1), ("Rs", rs, 14.5), ("Rso", rso, 18.8),
            ("Rnl", rnl, 3.5), ("Rn", rn, 7.6),
        ):
            with self.subTest(quantity=quantity):
                self.assertAlmostEqual(actual, printed, delta=0.05)

    def test_no_legacy_lower_cloud_floor_and_upper_cap(self):
        self.assertLess(net_longwave_radiation(15, 25, 1.5, 0, 20), 0)
        self.assertEqual(net_longwave_radiation(15, 25, 1.5, 20, 20),
                         net_longwave_radiation(15, 25, 1.5, 30, 20))

    def test_fao_example_18_daily_end_to_end(self):
        # Uccle, 6 July. Convert wind measured at 10 m (Eq. 47)
        # and infer Rs from sunshine (Eq. 35) before calling the daily model.
        tmin, tmax = 12.3, 21.5
        tmean = (tmin + tmax) / 2
        rhmin, rhmax = 63, 84
        latitude, elevation, day = 50.8, 100, 187
        wind_2m = (10 / 3.6) * 4.87 / math.log(67.8 * 10 - 5.42)
        ra = extraterrestrial_radiation(latitude, day)
        daylight = daylight_hours(latitude, day)
        # Eq. 34 gives N ≈ 16.1 h. The printed n/N line mistypes N as 16.3.
        rs = (0.25 + 0.50 * 9.25 / daylight) * ra
        rso = clear_sky_radiation(ra, elevation)
        pressure = atmospheric_pressure(elevation)
        es = mean_saturation_vapour_pressure(tmin, tmax)
        ea = actual_vapour_pressure(tmin, tmax, rhmin, rhmax)
        rnl = net_longwave_radiation(tmin, tmax, ea, rs, rso)
        rn = net_radiation(tmin, tmax, ea, rs, rso)
        result = fao56_daily(
            tmean_c=tmean, tmin_c=tmin, tmax_c=tmax, rhmin_pct=rhmin,
            rhmax_pct=rhmax, wind_2m_m_s=wind_2m, solar_radiation_mj_m2_day=rs,
            latitude_deg=latitude, elevation_m=elevation, day_of_year=day,
        )

        # Half of the last printed unit for each quantity in the FAO sheet.
        for quantity, actual, printed, tolerance in (
            ("u2", wind_2m, 2.078, 0.0005),
            ("P", pressure, 100.1, 0.05),
            ("delta", saturation_vapour_pressure_slope(tmean), 0.122, 0.0005),
            ("gamma", psychrometric_constant(pressure), 0.0666, 0.00005),
            ("es", es, 1.997, 0.0005),
            ("ea", ea, 1.409, 0.0005),
            ("VPD", vapour_pressure_deficit(es, ea), 0.589, 0.0005),
            ("Ra", ra, 41.09, 0.005),
            ("N", daylight, 16.1, 0.05),
            ("Rs", rs, 22.07, 0.005),
            ("Rso", rso, 30.90, 0.005),
            ("Rnl", rnl, 3.71, 0.005),
            ("Rn", rn, 13.28, 0.005),
            ("ET0", result, 3.88, 0.005),
        ):
            with self.subTest(quantity=quantity):
                self.assertAlmostEqual(actual, printed, delta=tolerance)

    def test_fao_example_20_hargreaves(self):
        # Lyon July: Tmax=26.6, Tmin=14.8, Ra=40.6; FAO reports 5.0 mm/day.
        self.assertAlmostEqual(hargreaves_samani(tmean_c=20.7, tmin_c=14.8,
                                                tmax_c=26.6, ra_mj_m2_day=40.6),
                               5.0, delta=0.05)

    def test_hargreaves_zero_range_and_units(self):
        self.assertEqual(hargreaves_samani(tmean_c=20, tmin_c=20, tmax_c=20, ra_mj_m2_day=30), 0)
        # Hand-verifiable: sqrt(range)=2, Tmean+17.8=20, Ra=.408^-1.
        self.assertAlmostEqual(hargreaves_samani(tmean_c=2.2, tmin_c=.2,
                                                tmax_c=4.2, ra_mj_m2_day=1/.408), .092)

    def test_negative_pm_not_silently_clipped(self):
        self.assertLess(penman_monteith_et0(tmean_c=15, wind_2m_m_s=0,
                                          net_radiation_mj_m2_day=-1, es_kpa=2,
                                          ea_kpa=2, delta_kpa_c=.1, gamma_kpa_c=.067), 0)

    def test_reject_missing_nonfinite_and_invalid_domains(self):
        cases = [
            (saturation_vapour_pressure, (float("nan"),)),
            (saturation_vapour_pressure, (None,)),
            (saturation_vapour_pressure, (-237.3,)),
            (atmospheric_pressure, (float("inf"),)),
            (psychrometric_constant, (0,)),
            (mean_saturation_vapour_pressure, (30, 20)),
            (actual_vapour_pressure, (15, 25, 80, 20)),
            (actual_vapour_pressure, (15, 25, 20, 101)),
            (vapour_pressure_deficit, (1, 2)),
            (extraterrestrial_radiation, (91, 100)),
            (extraterrestrial_radiation, (40, 0)),
            (extraterrestrial_radiation, (40, 367)),
            (extraterrestrial_radiation, (40, 1.5)),
            (net_longwave_radiation, (15, 25, 1, 0, 0)),
            (clear_sky_radiation, (-1, 100)),
        ]
        for function, arguments in cases:
            with self.subTest(function=function.__name__, arguments=arguments):
                with self.assertRaises(ValueError):
                    function(*arguments)
        with self.assertRaises(ValueError):
            hargreaves_samani(tmean_c=20, tmin_c=20, tmax_c=19, ra_mj_m2_day=30)
        with self.assertRaises(ValueError):
            penman_monteith_et0(tmean_c=15, wind_2m_m_s=-1,
                               net_radiation_mj_m2_day=5, es_kpa=2, ea_kpa=1,
                               delta_kpa_c=.1, gamma_kpa_c=.067)


if __name__ == "__main__":
    unittest.main()
