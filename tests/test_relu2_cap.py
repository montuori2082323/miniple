from dataclasses import asdict
import math
import unittest

import torch
from torch import nn

from model import MiniPLE, MiniPLEConfig, ReLU2MLP


class ReLU2CapTests(unittest.TestCase):
    def test_stock_and_cap50_forward_backward(self):
        z = torch.tensor([[-2.0, 0.0, 2.0, math.sqrt(50.0), 8.0]], requires_grad=True)
        outputs = {}
        gradients = {}
        for variant in ("stock", "cap50"):
            cfg = MiniPLEConfig(d_model=5, d_ff=5, relu2_variant=variant)
            mlp = ReLU2MLP(cfg)
            mlp.norm = nn.Identity()
            mlp.fc1 = nn.Identity()
            mlp.fc2 = nn.Identity()
            value = mlp(z)
            value.sum().backward()
            outputs[variant] = value.detach()
            gradients[variant] = z.grad.detach().clone()
            z.grad = None

        torch.testing.assert_close(outputs["stock"], torch.tensor([[0.0, 0.0, 4.0, 50.0, 64.0]]))
        torch.testing.assert_close(outputs["cap50"], torch.tensor([[0.0, 0.0, 4.0, 50.0, 50.0]]))
        torch.testing.assert_close(gradients["stock"], torch.tensor([[0.0, 0.0, 4.0, 2 * math.sqrt(50.0), 16.0]]))
        torch.testing.assert_close(gradients["cap50"], torch.tensor([[0.0, 0.0, 4.0, 2 * math.sqrt(50.0), 0.0]]))
        self.assertTrue(torch.isfinite(outputs["cap50"]).all())
        self.assertTrue(torch.isfinite(gradients["cap50"]).all())

    def test_checkpoint_config_defaults_old_checkpoints_to_stock(self):
        old_config = asdict(MiniPLEConfig())
        old_config.pop("relu2_variant")
        self.assertEqual(MiniPLEConfig.from_checkpoint(old_config).relu2_variant, "stock")
        candidate = MiniPLEConfig.from_checkpoint(asdict(MiniPLEConfig(relu2_variant="cap50")))
        self.assertEqual(candidate.relu2_variant, "cap50")

    def test_variant_adds_no_parameters(self):
        stock = ReLU2MLP(MiniPLEConfig(d_model=8, d_ff=16, relu2_variant="stock"))
        candidate = ReLU2MLP(MiniPLEConfig(d_model=8, d_ff=16, relu2_variant="cap50"))
        self.assertEqual(stock.state_dict().keys(), candidate.state_dict().keys())
        self.assertEqual(sum(p.numel() for p in stock.parameters()),
                         sum(p.numel() for p in candidate.parameters()))
        del stock, candidate
        model = MiniPLE(MiniPLEConfig(relu2_variant="cap50"))
        self.assertEqual(model.num_parameters(), 146_496_016)

    def test_matched_seed_keeps_initial_weights_identical(self):
        config = dict(vocab_size=32, max_seq_len=4, n_layers=1, d_model=8, d_ff=16,
                      n_heads=2, n_kv_heads=1, head_dim=4, local_window=4,
                      attention_pattern="G", ple_dim=4)
        torch.manual_seed(1337)
        stock = MiniPLE(MiniPLEConfig(**config, relu2_variant="stock"))
        torch.manual_seed(1337)
        candidate = MiniPLE(MiniPLEConfig(**config, relu2_variant="cap50"))
        self.assertEqual(stock.state_dict().keys(), candidate.state_dict().keys())
        for name, value in stock.state_dict().items():
            torch.testing.assert_close(value, candidate.state_dict()[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
