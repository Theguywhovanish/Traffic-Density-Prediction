"""Junction fixtures check algebra only. They are not a PEMS04 mapping."""
import unittest

import numpy as np

from traffic_density.cleaning import audit_case, VerifiedTopology, clean_tick, load_verified_topology


class FlowBalanceTests(unittest.TestCase):
    def merge(self, values):
        topology = VerifiedTopology([{"id": "merge", "incoming": [0, 1], "outgoing": [2]}],
                                    "test fixture")
        raw = np.zeros((3, 3))
        raw[:, 0] = values
        return clean_tick(raw, 1, np.empty((0, 3)), np.array([], dtype=int), topology)

    def test_missing_prior_does_not_pull_solution_to_zero(self):
        result = self.merge([80, 20, np.nan])
        np.testing.assert_allclose(result.values[:, 0], [80, 20, 100])
        self.assertIsNone(result.provenance[0]["source_tick"])

    def test_underdetermined_merge_stays_missing(self):
        for downstream in (100, np.nan):
            result = self.merge([np.nan, np.nan, downstream])
            self.assertTrue(np.isnan(result.values[:2, 0]).all())
            self.assertEqual(result.provenance, [])

    def test_no_topology_uses_only_history(self):
        result = clean_tick(np.array([[np.nan, 0, 60]]), 2, np.array([[12]]),
                            np.array([1]), load_verified_topology(None, 1))
        self.assertEqual(result.values[0, 0], 12)

    def test_audit_both_directions_and_freeze_validation_weight(self):
        a = np.arange(12, dtype=float)
        flow = np.column_stack((a, 2*a, 3*a))
        for incoming, outgoing in [([0, 1], [2]), ([2], [0, 1])]:
            for sid in range(3):
                row = audit_case(flow, incoming, outgoing, sid, 3, 8)
                self.assertEqual(row["balance_mae"], 0)
                self.assertEqual(row["validation_weight"], 1)
                changed = flow.copy()
                changed[8:, sid] += 50
                row = audit_case(changed, incoming, outgoing, sid, 3, 8)
                self.assertEqual(row["validation_weight"], 1)
                self.assertEqual(row["balance_mae"], 50)
