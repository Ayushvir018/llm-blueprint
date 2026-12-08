import os
import sys
import unittest
import torch

# Ensure src/ is on sys.path regardless of where unittest is invoked from
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from components.activations import SiGLU
from components.norm_layers import RMSNorm
from components.rope import get_rotation_matrix, RoPE
from components.attentions import (
    EfficientSlidingWindowMultiheadAttention,
    SlidingWindowMultiheadAttention,
)
from components.moe import FeedForward, MoeLayer
from transformer.blocks import TransformerBlock
from transformer.model import Transformer


class TestActivations(unittest.TestCase):
    def test_siglu_shape_and_math(self):
        torch.manual_seed(42)
        layer = SiGLU(in_features=8, out_features=16)
        x = torch.randn(2, 5, 8, requires_grad=True)
        out = layer(x)

        self.assertEqual(out.shape, (2, 5, 16))
        expected = layer.W(x) * torch.sigmoid(layer.W_g(x))
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(layer.W.weight.grad)
        self.assertIsNotNone(layer.W_g.weight.grad)


class TestRMSNorm(unittest.TestCase):
    def test_rmsnorm_shape_and_unit_rms(self):
        torch.manual_seed(42)
        norm = RMSNorm(hidden_size=12)
        x = torch.randn(2, 6, 12) * 5.0
        out = norm(x)

        self.assertEqual(out.shape, x.shape)
        rms = torch.sqrt(out.pow(2).mean(dim=-1))
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-4))

    def test_rmsnorm_gradient(self):
        norm = RMSNorm(hidden_size=8)
        x = torch.randn(2, 4, 8, requires_grad=True)
        norm(x).sum().backward()
        self.assertIsNotNone(norm.weight.grad)
        self.assertIsNotNone(x.grad)


class TestRoPE(unittest.TestCase):
    def test_rotation_matrix_unit_magnitude(self):
        rot = get_rotation_matrix(dim=8, context_size=16, period=10000.0)
        self.assertEqual(rot.shape, (16, 4))
        self.assertTrue(torch.allclose(rot.abs(), torch.ones(16, 4), atol=1e-6))

    def test_rope_preserves_shape_and_norm(self):
        torch.manual_seed(42)
        batch, heads, seq_len, head_dim = 2, 3, 10, 8
        rot = get_rotation_matrix(dim=head_dim, context_size=16, period=10000.0)
        rope = RoPE(rot)

        q = torch.randn(batch, heads, seq_len, head_dim)
        k = torch.randn(batch, heads, seq_len, head_dim)
        q_rot, k_rot = rope(q, k)

        self.assertEqual(q_rot.shape, q.shape)
        self.assertEqual(k_rot.shape, k.shape)
        self.assertTrue(torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5))
        self.assertTrue(torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-5))


class TestAttentions(unittest.TestCase):
    def test_efficient_sliding_window_attention(self):
        torch.manual_seed(42)
        hidden_size, num_heads, window_size = 12, 3, 5
        rot = get_rotation_matrix(hidden_size // num_heads, context_size=32, period=10000.0)
        attn = EfficientSlidingWindowMultiheadAttention(hidden_size, num_heads, window_size, rot)

        x = torch.randn(2, 10, hidden_size, requires_grad=True)
        out = attn(x)
        self.assertEqual(out.shape, (2, 10, hidden_size))

        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(attn.qkv_linear.weight.grad)

    def test_naive_sliding_window_attention(self):
        torch.manual_seed(42)
        attn = SlidingWindowMultiheadAttention(hidden_size=12, num_heads=3, window_size=5)
        x = torch.randn(2, 10, 12)
        out = attn(x)
        self.assertEqual(out.shape, (2, 10, 12))

    def test_invalid_head_divisibility_raises(self):
        rot = get_rotation_matrix(4, context_size=16, period=10000.0)
        with self.assertRaises(AssertionError):
            EfficientSlidingWindowMultiheadAttention(hidden_size=10, num_heads=3, window_size=5, rotation_matrix=rot)


class TestMoE(unittest.TestCase):
    def test_feedforward_shape_and_grad(self):
        ff = FeedForward(hidden_size=12, d_ff=20)
        x = torch.randn(2, 6, 12, requires_grad=True)
        out = ff(x)
        self.assertEqual(out.shape, (2, 6, 12))
        out.sum().backward()
        self.assertIsNotNone(x.grad)

    def test_moe_layer_shape_and_routing(self):
        torch.manual_seed(42)
        moe = MoeLayer(hidden_size=12, d_ff=20, num_experts=4, n_experts_per_token=2)
        x = torch.randn(2, 6, 12, requires_grad=True)
        out = moe(x)
        self.assertEqual(out.shape, (2, 6, 12))
        out.sum().backward()
        self.assertIsNotNone(moe.gate.weight.grad)


class TestTransformerModel(unittest.TestCase):
    def test_transformer_block(self):
        hidden_size, num_heads = 12, 3
        rot = get_rotation_matrix(hidden_size // num_heads, context_size=32, period=10000.0)
        block = TransformerBlock(
            hidden_size=hidden_size,
            num_heads=num_heads,
            window_size=5,
            d_ff=20,
            num_experts=4,
            n_experts_per_token=2,
            rotation_matrix=rot,
        )
        x = torch.randn(2, 8, hidden_size)
        out = block(x)
        self.assertEqual(out.shape, x.shape)

    def test_full_transformer_forward_and_backward(self):
        torch.manual_seed(42)
        vocab_size = 50
        model = Transformer(
            vocabulary_size=vocab_size,
            hidden_size=12,
            num_heads=3,
            window_size=5,
            d_ff=20,
            num_experts=4,
            n_experts_per_token=2,
            n_blocks=2,
            max_seq_len=32,
        )
        input_ids = torch.randint(0, vocab_size, (2, 10))
        logits = model(input_ids)
        self.assertEqual(logits.shape, (2, 10, vocab_size))

        logits.sum().backward()
        self.assertIsNotNone(model.embedding.weight.grad)
        self.assertIsNotNone(model.out.weight.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)

