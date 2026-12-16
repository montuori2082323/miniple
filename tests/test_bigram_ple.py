import io
import os
from dataclasses import asdict
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import model as model_module
from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW


def tiny(mode="bigram"):
    return MiniPLEConfig(vocab_size=32768, max_seq_len=12, n_layers=2,
                         d_model=8, d_ff=16, n_heads=2, n_kv_heads=1,
                         head_dim=4, local_window=3, attention_pattern="GL",
                         attn_backend="sdpa", loss_backend="chunked", ple_mode=mode)


def scalar_hash(key, salt):
    h = (key ^ salt) & 0xffffffff
    h ^= h >> 16
    h = h * 0x85ebca6b & 0xffffffff
    h ^= h >> 13
    h = h * 0xc2b2ae35 & 0xffffffff
    return (h ^ (h >> 16)) >> 17


def cpu_cached_attention(q, k, v, kc, vc, lengths, sinks,
                         window_left=-1, rotary_cos=None, rotary_sin=None):
    """Independent slow cache oracle; substitutes only the unavailable CUDA kernel."""
    outputs = []
    for row in range(len(q)):
        start = int(lengths[row])
        end = start + q.shape[1]
        qr, kr = q[row], k[row]
        if rotary_cos is not None:
            cos = rotary_cos[start:end, None, :]
            sin = rotary_sin[start:end, None, :]
            def rotate(x):
                a, b = x[..., ::2], x[..., 1::2]
                return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)
            qr, kr = rotate(qr), rotate(kr)
        kc[row, start:end].copy_(kr)
        vc[row, start:end].copy_(v[row])
        repeat = qr.shape[1] // kr.shape[1]
        keys = kc[row, :end].repeat_interleave(repeat, dim=1).transpose(0, 1)
        vals = vc[row, :end].repeat_interleave(repeat, dim=1).transpose(0, 1)
        scores = qr.transpose(0, 1) @ keys.transpose(-1, -2) / q.shape[-1] ** 0.5
        pos = torch.arange(start, end)[:, None]
        past = torch.arange(end)[None, :]
        mask = past <= pos
        if window_left >= 0:
            mask &= past >= pos - window_left
        scores.masked_fill_(~mask, -torch.inf)
        scores = torch.cat((scores, sinks[:, None, None].expand(-1, end-start, 1)), -1)
        probs = scores.softmax(-1)[..., :-1]
        outputs.append((probs @ vals).transpose(0, 1))
    return torch.stack(outputs)


class BigramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_hash_matches_unsigned_scalar_and_collisions(self):
        self.assertTrue(hasattr(model_module, "bigram_hash"), "missing deterministic hash")
        keys = [0, 1, (1 << 30)-1, 0x7fffffff, 0x80000000, 0xffffffff]
        keys += list(range(10000))
        keys = list(dict.fromkeys(keys))
        for salt in (0x9e3779b9, 0x85ebca6b):
            actual = model_module.bigram_hash(torch.tensor(keys), salt)
            self.assertEqual(actual.tolist(), [scalar_hash(k, salt) for k in keys])
            self.assertLess(actual.unique().numel(), len(keys))
        self.assertNotEqual(scalar_hash(0, 0x9e3779b9), scalar_hash(0, 0x85ebca6b))
        for pair,salt,bucket in (((124,304),0x9e3779b9,18743),((37,214),0x85ebca6b,32560)):
            self.assertEqual(model_module.bigram_hash(torch.tensor(pair),salt).tolist(),[bucket,bucket])

    def test_legacy_config_and_invalid_treatments(self):
        old = asdict(MiniPLEConfig())
        for key in list(old):
            if key.startswith("ple_") and key != "ple_dim":
                del old[key]
        self.assertEqual(MiniPLEConfig.from_checkpoint(old).ple_mode, "stock")
        for change in ({"ple_mode": "unknown"}, {"ple_layer": 0},
                       {"ple_dim": 32}, {"ple_hash_salt_a": 0}):
            cfg = tiny()
            for key, value in change.items():
                setattr(cfg, key, value)
            with self.assertRaises(ValueError):
                cfg.validate()

    def test_actual_parameter_counts_and_identical_split_initialization(self):
        for mode in ("stock", "split", "bigram"):
            m = MiniPLE(MiniPLEConfig(ple_mode=mode))
            self.assertEqual(m.num_parameters(), 146496016)
            self.assertTrue(all(p.device.type == "cpu" for p in m.parameters()))
            del m
        torch.manual_seed(1337)
        split = MiniPLE(tiny("split"))
        torch.manual_seed(1337)
        hybrid = MiniPLE(tiny())
        for name, value in split.state_dict().items():
            torch.testing.assert_close(value, hybrid.state_dict()[name], rtol=0, atol=0)
        opt = MuonAdamW(hybrid, lr=.001, muon_lr=.001, weight_decay=.1, betas=(.9,.95))
        names = opt.param_groups[1]["param_names"]
        self.assertIn("ple_bigram_a.weight", names)
        self.assertIn("ple_bigram_b.weight", names)

    def test_boundaries_and_split_lookup(self):
        m = MiniPLE(tiny())
        ids = torch.tensor([[7, 9, m.cfg.ple_bos_id, 11], [19, 9, m.cfg.ple_bos_id, 11]])
        a, b = m.ple_indices(ids)
        self.assertEqual(a[:, 0].tolist(), [7, 19])
        self.assertEqual(a[:, 2].tolist(), [m.cfg.ple_bos_id]*2)
        self.assertEqual(a[:, 3].tolist(), [scalar_hash(m.cfg.ple_bos_id*32768+11, m.cfg.ple_hash_salt_a)]*2)
        self.assertNotEqual(a[0, 1], a[1, 1])
        lengths = torch.tensor([2, 0], dtype=torch.int32)
        pred = torch.tensor([7, 19])
        ca, cb = m.ple_indices(torch.tensor([[9],[9]]), pred, lengths)
        self.assertEqual(ca[:, 0].tolist(), [int(a[0, 1]), 9])
        s = MiniPLE(tiny("split"))
        sa, sb = s.ple_indices(ids)
        torch.testing.assert_close(sa, ids)
        torch.testing.assert_close(sb, ids)

    def test_split_layout_reassembles_stock_channels_in_every_layer(self):
        stock = MiniPLE(tiny("stock"))
        split = MiniPLE(tiny("split"))
        with torch.no_grad():
            weights = stock.ple_embedding.weight
            split.ple_embedding.weight.copy_(torch.cat((weights[:,:96],weights[:,128:]),dim=1))
            split.ple_bigram_a.weight.copy_(weights[:,96:112])
            split.ple_bigram_b.weight.copy_(weights[:,112:128])
            split.ple_context_proj.weight.zero_(); stock.ple_context_proj.weight.zero_()
            ids = torch.tensor([[1,2,32759,4],[5,6,7,8]])
            emb = stock.token_embedding(ids)
            torch.testing.assert_close(stock._build_ple(ids,emb),split._build_ple(ids,emb),rtol=0,atol=0)

    def test_causality_gradients_and_serialization(self):
        m = MiniPLE(tiny()).eval()
        for block in m.blocks:
            torch.nn.init.normal_(block.attn.out_proj.weight, std=.02)
        x = torch.tensor([[1, 2, 32759, 4], [8, 9, 10, 11]])
        logits = m(x)["logits"]
        changed = x.clone(); changed[:, 3] = 100
        torch.testing.assert_close(logits[:, :3], m(changed)["logits"][:, :3], rtol=0, atol=0)
        loss = m(x, (x+1) % 32768)
        loss.backward()
        for name in ("ple_embedding.weight", "ple_bigram_a.weight", "ple_bigram_b.weight",
                     "ple_context_proj.weight", "blocks.1.ple.gate.weight"):
            grad = dict(m.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(float(grad.abs().sum()), 0, name)
        buffer = io.BytesIO()
        torch.save({"model_config": asdict(m.cfg), "model": m.state_dict()}, buffer)
        buffer.seek(0)
        state = torch.load(buffer, weights_only=False)
        restored = MiniPLE(MiniPLEConfig.from_checkpoint(state["model_config"])).eval()
        restored.load_state_dict(state["model"], strict=True)
        torch.testing.assert_close(logits, restored(x)["logits"], rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            MiniPLE(tiny("stock")).load_state_dict(state["model"], strict=True)

    def test_full_cached_chunk_boundaries_and_reset(self):
        m = MiniPLE(tiny()).eval()
        # Nonzero attention output weights ensure parity exercises the cache.
        for block in m.blocks:
            torch.nn.init.normal_(block.attn.out_proj.weight, std=.02)
        x = torch.tensor([[1,2,32759,4,5,6,7], [9,32759,11,12,13,32759,15]])
        expected = m(x)["logits"]
        with patch.object(model_module, "cached_attention_with_sink", cpu_cached_attention), torch.no_grad():
            for chunks in ((1,1,1,1,1,1,1), (2,2,2,1), (3,4)):
                shape = (2, 12, 1, 4)
                cache = [(torch.empty(shape), torch.empty(shape)) for _ in m.blocks]
                lengths = torch.zeros(2, dtype=torch.int32)
                pred = torch.full((2,), -1, dtype=torch.long)
                for repeat in range(2):
                    lengths.zero_(); pred.zero_()
                    offset = 0
                    for count in chunks:
                        offset += count
                        got = m.forward_cached(x[:,offset-count:offset], cache, lengths, pred)
                        torch.testing.assert_close(got, expected[:,offset-1], atol=2e-6, rtol=2e-5)
                        torch.testing.assert_close(pred, x[:,offset-1])
                    self.assertEqual(lengths.tolist(), [7,7])
            with self.assertRaises(ValueError):
                m.forward_cached(x[:,:1], cache, lengths)

    def test_cpu_generator_partial_prefill_reset_and_compiled_state_mutation(self):
        from inference import KVGenerator
        m = MiniPLE(tiny()).eval()
        for block in m.blocks:
            torch.nn.init.normal_(block.attn.out_proj.weight, std=.02)
        g = KVGenerator.__new__(KVGenerator)
        g.model, g.batch_size, g.temperature = m, 2, 0
        g.token = torch.zeros((2,1), dtype=torch.long)
        g.lengths = torch.zeros(2,dtype=torch.int32)
        g.previous_ids = torch.zeros(2,dtype=torch.long)
        shape = (2,12,1,4)
        g.cache = [(torch.empty(shape),torch.empty(shape)) for _ in m.blocks]
        g.graph, g.prepared = None, True
        g.decode = m.forward_cached
        with patch.object(model_module,"cached_attention_with_sink",cpu_cached_attention), torch.no_grad():
            for chunk_size in (1,3,4):
                g.prefill_chunk_size = chunk_size
                for prompt in (torch.tensor([[1,2,32759,4,5],[9,32759,11,12,13]]),
                               torch.tensor([[14,15,16,32759,18],[21,22,23,24,25]])):
                    dense = prompt.clone()
                    expected = []
                    for _ in range(3):
                        token = m(dense)["logits"][:,-1].argmax(-1,keepdim=True)
                        expected.append(token); dense = torch.cat((dense,token),1)
                    torch.testing.assert_close(g.generate(prompt,3),torch.cat(expected,1))
        ids = torch.tensor([[1,2],[9,32759]])
        # Pure lookup is compiled on CPU; real FlashAttention capture remains GPU-only.
        compiled = torch.compile(m.ple_indices, backend="eager", fullgraph=True)
        for length in (0,3):
            g.lengths.fill_(length)
            expected = m.ple_indices(ids,g.previous_ids,g.lengths)
            got = compiled(ids,g.previous_ids,g.lengths)
            for a,b in zip(expected,got):
                torch.testing.assert_close(a,b)

    def test_resume_rejects_split_to_bigram_even_with_same_shapes(self):
        from train import validate_ple_resume
        validate_ple_resume(MiniPLEConfig(), "stock")
        with self.assertRaises(ValueError):
            validate_ple_resume(tiny("split"), "bigram")
        a = MiniPLE(tiny())
        opt = MuonAdamW(a, lr=.001, muon_lr=.001, weight_decay=.1, betas=(.9,.95))
        a(torch.tensor([[1,2,3]]), torch.tensor([[2,3,4]])).backward()
        opt.step()
        b = MiniPLE(tiny()); b.load_state_dict(a.state_dict())
        restored = MuonAdamW(b, lr=.001, muon_lr=.001, weight_decay=.1, betas=(.9,.95))
        state = io.BytesIO()
        torch.save(opt.state_dict(), state); state.seek(0)
        restored.load_state_dict(torch.load(state, weights_only=False))
        for m, o in ((a,opt),(b,restored)):
            o.zero_grad()
            m(torch.tensor([[1,2,3]]), torch.tensor([[2,3,4]])).backward()
            o.step()
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)


@unittest.skipUnless(os.environ.get("MINIPLE_TEST_CUDA") == "1", "requires explicit exclusive GPU authorization")
class CudaHashTests(unittest.TestCase):
    def test_hash_cpu_cuda(self):
        keys = torch.arange(100000, dtype=torch.long)
        for salt in (0x9e3779b9, 0x85ebca6b):
            torch.testing.assert_close(model_module.bigram_hash(keys, salt),
                                       model_module.bigram_hash(keys.cuda(), salt).cpu())

    def test_real_generator_eager_compile_graph_and_reuse(self):
        from inference import KVGenerator
        cfg = tiny(); cfg.d_model=32; cfg.head_dim=16; cfg.attn_backend="flash"
        m = MiniPLE(cfg).to(device="cuda",dtype=torch.bfloat16).eval()
        for block in m.blocks:
            torch.nn.init.normal_(block.attn.out_proj.weight,std=.02)
        prompt = torch.tensor([[1,2,32759,4,5],[9,32759,11,12,13]],device="cuda")
        with torch.inference_mode():
            dense_logits = m(prompt)["logits"]
            for chunk_size in (1,3):
                shape = (2,12,1,16)
                cache = [(torch.empty(shape,device="cuda",dtype=torch.bfloat16),
                          torch.empty(shape,device="cuda",dtype=torch.bfloat16)) for _ in m.blocks]
                lengths = torch.zeros(2,device="cuda",dtype=torch.int32)
                previous = torch.zeros(2,device="cuda",dtype=torch.long)
                for start in range(0,5,chunk_size):
                    end = min(start+chunk_size,5)
                    logits = m.forward_cached(prompt[:,start:end].contiguous(),cache,lengths,previous)
                    torch.testing.assert_close(logits,dense_logits[:,end-1],atol=.02,rtol=.02)
        for compile_decode,cuda_graph in ((False,False),(True,False),(True,True)):
            for chunk_size in (1,3):
                g = KVGenerator(m,2,temperature=0,compile_decode=compile_decode,
                                cuda_graph=cuda_graph,prefill_chunk_size=chunk_size)
                for _ in range(2):
                    prompt = torch.tensor([[1,2,32759,4,5],[9,32759,11,12,13]],device="cuda")
                    dense, expected = prompt, []
                    for _ in range(3):
                        with torch.no_grad():
                            token = m(dense)["logits"][:,-1].argmax(-1,keepdim=True)
                        expected.append(token); dense=torch.cat((dense,token),1)
                    torch.testing.assert_close(g.generate(prompt,3),torch.cat(expected,1))


if __name__ == "__main__":
    unittest.main()
