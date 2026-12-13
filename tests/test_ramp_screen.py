"""Check alignment, direction, leakage and masking in the historical ramp audit."""
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from screen_ramps import DAY, TEST, TRAIN, match_tensor, screen, triplets


class RampScreenTests(unittest.TestCase):
    def setUp(self):
        self.stations = [dict(ID=str(i), Fwy="1", Dir="S", Abs_PM=str(i/4),
                              Latitude=str(37+i/100), Type="OR" if i == 2 else "ML")
                         for i in (1, 2, 3)]
        self.ids = np.array([1, 2, 3])
        t = np.arange(31*DAY)
        main = 100 + t % 6
        ramp = 20 + t % 8
        self.y = np.column_stack((main + ramp, ramp, main)).astype(float)
        self.good = np.ones_like(self.y, dtype=bool)

    def test_southbound_and_off_ramp(self):
        self.stations[1]["Type"] = "FR"
        self.y[:, 0] -= 2 * self.y[:, 1]
        _, rows = screen(self.y, self.good, self.ids, self.stations)
        self.assertEqual(rows[0]["upstream"], 3)
        self.assertEqual(rows[0]["balance_mae"], 0)

    def test_mask_and_weight_frozen_before_test(self):
        self.good[TEST+1, 1] = False
        self.y[TEST:, 0] = 999
        _, rows = screen(self.y, self.good, self.ids, self.stations)
        self.assertEqual(rows[0]["weight"], 1)
        self.assertEqual(rows[0]["test_ticks"], 5*DAY-1)

    def test_ambiguous_postmile_excluded(self):
        self.stations.append(dict(self.stations[1], ID="4"))
        self.assertFalse(list(triplets(self.stations)))

    def test_alignment_uses_train_only_and_rejects_ties(self):
        tensor = self.y[:, 1:2].copy()
        tensor[TRAIN:] = 0
        self.assertEqual(list(match_tensor(tensor, self.y, self.good, self.ids)), [2])
        self.y[:, 2] = self.y[:, 1]
        self.assertFalse(match_tensor(tensor, self.y, self.good, self.ids))
