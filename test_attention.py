import unittest

import torch

from count_pairs import count_pairs
from full_price_attention import FullPriceAttention, FullPriceNet, local_mask


class TestFullPrice(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_invoice(self):
        for h in range(1, 13):
            for w in range(1, 13):
                mask = local_mask(h, w)
                self.assertEqual(count_pairs(h, w), (mask.numel(), mask.sum().item()))
        with self.assertRaises(ValueError):
            count_pairs(0, 4)

    def test_actual_bill(self):
        # Saved softmax activations must really have B * heads * N * N entries.
        shapes = []

        def pack(tensor):
            shapes.append(tuple(tensor.shape))
            return tensor

        a = FullPriceAttention(8, 2)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            a(torch.randn(3, 4, 5, 8)).sum().backward()
        self.assertIn((3, 2, 20, 20), shapes)

    def test_against_local_only(self):
        # Reference implementation never evaluates a distant pair.
        layer = FullPriceAttention(8, 2).double()
        for h, w in [(1, 1), (1, 7), (5, 4)]:
            x = torch.randn(1, h, w, 8, dtype=torch.double, requires_grad=True)
            q, k, v = layer.qkv(x).view(h, w, 3, 2, 4).unbind(2)
            results = []
            for y in range(h):
                for col in range(w):
                    box = (slice(max(0, y-1), y+2), slice(max(0, col-1), col+2))
                    scores = (q[y, col] * k[box]).sum(-1).reshape(-1, 2, 1) / 2
                    results.append((scores.softmax(0) * v[box].reshape(-1, 2, 4)).sum(0))
            ref = layer.proj(torch.stack(results).view(1, h, w, 8))
            out = layer(x)
            torch.testing.assert_close(out, ref)
            grad = torch.randn_like(out)
            torch.testing.assert_close(torch.autograd.grad(out, x, grad)[0],
                                       torch.autograd.grad(ref, x, grad)[0])

    def test_short_sighted_classifier(self):
        model = FullPriceNet(depth=2)
        x = torch.randn(2, 3, 16, 16, requires_grad=True)
        logits = model(x)
        different = torch.randn_like(x)
        different[:, :, 6:11, 6:11] = x.detach()[:, :, 6:11, 6:11]
        torch.testing.assert_close(logits, model(different), atol=0, rtol=0)
        logits[:, 0].sum().backward()
        expected = torch.zeros(2, 16, 16, dtype=torch.bool)
        expected[:, 6:11, 6:11] = True
        self.assertTrue(torch.equal(x.grad.abs().sum(1) > 0, expected))


if __name__ == "__main__":
    unittest.main()
