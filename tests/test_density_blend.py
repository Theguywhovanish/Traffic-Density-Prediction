"""Validation-only selection and forecast-time behavior of the density blend."""
import unittest

import numpy as np

from traffic_density.density_blend import combine, select_rule


class DensityBlendTests(unittest.TestCase):
    def test_switch_uses_forecast_speed_and_no_future_observation(self):
        speed = np.array([2., 4., 65., 70.])
        ratio = np.array([110., 120., 4., 6.])
        direct = np.array([55., 58., 7., 9.])
        truth = np.array([55., 58., 4., 6.])
        rule = select_rule(ratio, direct, speed, truth)
        np.testing.assert_allclose(combine(ratio, direct, speed, rule), truth)
        self.assertEqual(rule["low_weight"], 1)
        self.assertEqual(rule["high_weight"], 0)

    def test_mae_guard_rejects_rmse_only_improvement(self):
        ratio = np.array([10., 10., 10., 18.])
        head = np.array([13., 13., 13., 10.])
        speed = np.full(4, 65.)
        rule = select_rule(ratio, head, speed, np.full(4, 10.))
        np.testing.assert_array_equal(combine(ratio, head, speed, rule), ratio)

    def test_nonfinite_values_rejected(self):
        x = np.ones(4)
        with self.assertRaises(ValueError):
            select_rule(x, x, x, np.array([1., 1., 1., np.nan]))
