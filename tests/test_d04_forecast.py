"""Exercise the optional Torch benchmark with small, independent arrays."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Optional STID dependency is not installed")

from benchmark_d04_flow import Dataset, FlowSTID, H, origins, residual, balance_penalty, score


class FlowForecastTests(unittest.TestCase):
    def setUp(self):
        self.data = Dataset.__new__(Dataset)
        d = self.data
        d.device, d.scale = "cpu", 1.
        d.ix = torch.tensor([[0], [1], [2]])
        d.sign = torch.tensor([1.])
        d.calendar = torch.zeros(50, 4)
        d.flow = torch.arange(50.)[:, None].repeat(1, 3)
        d.valid = torch.ones_like(d.flow, dtype=torch.bool)
        d.window = d.flow.unfold(0, 2 * H, 1)
        d.masks = d.valid.unfold(0, 2 * H, 1)

    def test_history_no_future_and_split_boundaries(self):
        d = self.data
        steps = torch.tensor([H-1])
        model = FlowSTID(3).eval()
        before, labels, last, _ = d.batch(model, steps)
        self.assertEqual(last[0, 0, 0], H-1)
        torch.testing.assert_close(labels[0, 0], torch.arange(H, 2*H).float())
        d.flow[H:] = 999
        d.valid[H:] = False
        after, _, _, mask = d.batch(model, steps)
        torch.testing.assert_close(before, after)
        self.assertFalse(mask.any())
        self.assertEqual(origins(20, 50)[0], 20)
        self.assertEqual(origins(20, 50)[-1] + H, 49)

    def test_signed_gaps_and_missing_branch_gradient(self):
        ix = self.data.ix
        p = torch.tensor([[[10., 10.], [3., 4.], [12., 20.]]], requires_grad=True)
        m = torch.ones_like(p, dtype=torch.bool)
        m[0, 1, 1] = False
        torch.testing.assert_close(residual(p, ix, -self.data.sign), torch.tensor([[[-5., -14.]]]))
        self.assertEqual(balance_penalty(p, p.detach(), m, ix, self.data.sign, "observed").item(), 0.)
        cost = balance_penalty(p, p.detach(), m, ix, self.data.sign, "zero")
        self.assertEqual(cost.item(), 1.)
        cost.backward()
        torch.testing.assert_close(p.grad, torch.tensor([[[1., 0.], [1., 0.], [-1., 0.]]]))

    def test_paired_denominators_and_gap_metric(self):
        d = self.data
        d.valid[H, 1] = False

        class RepeatLast(torch.nn.Module):
            def forward(self, flow, mask, calendar):
                return flow[:, :, -1:].expand(-1, -1, H)

        result = score(RepeatLast(), d, np.array([H-1, H+1]))
        self.assertEqual(result['5']['n'], 5)
        self.assertEqual(result['5']['triples_n'], 1)
        self.assertEqual(result['all']['n'], 6 * H - 1)
        self.assertEqual(result['all']['mae'], result['all']['persistence_mae'])
        self.assertEqual(result['15']['gap_mae'], 3.)
        self.assertEqual(result['60']['rmse'], 12.)
