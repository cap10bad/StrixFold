#!/usr/bin/env python3
"""inventory_checkpoint.py: rank plans and inventory checks for EXL3 and mixed dense checkpoints.

    python3 -m unittest tools/dsv41-hip/test_inventory_checkpoint.py
"""
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inventory_checkpoint as inv  # noqa: E402
from input_common import InputError  # noqa: E402

CONFIG = {
    "model_type": "deepseek_v41",
    "quantization_config": {"quant_method": "exl3", "codebook": "mul1"},
    "text_config": {
        "vocab_size": 256,
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "head_dim": 128,
        "q_lora_rank": 128,
        "o_lora_rank": 128,
        "o_groups": 2,
        "sliding_window": 128,
        "n_routed_experts": 1,
        "n_shared_experts": 1,
        "num_experts_per_tok": 1,
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "compress_ratios": [2, 0],
        "kv_source_layer_ids": [0],
        "index_source_layer_ids": [0],
        "index_n_heads": 2,
        "index_head_dim": 128,
        "index_topk": 16,
        "candidate_source_layer_id": 0,
        "candidate_topk_blocks": 16,
        "candidate_block_size": 8,
        "hc_mult": 1,
        "hc_sinkhorn_iters": 4,
        "hc_eps": 1e-6,
        "engram_layer_ids": [0],
        "engram_num_embeddings": [1000],
        "engram_max_ngram_size": 3,
        "engram_vocab_size": 1000,
        "engram_n_heads": 2,
        "engram_head_dim": 128,
        "engram_pad_token_id": 0,
        "engram_compressed_vocab_size": 100,
        "num_nextn_predict_layers": 1,
        "dspark_block_size": 1,
        "dspark_noise_token_id": 5,
        "dspark_target_layer_ids": [0],
        "dspark_markov_rank": 64,
        "dspark_n_routed_experts": 1,
        "dspark_num_experts_per_tok": 1,
        "max_position_embeddings": 1024,
        "rope_theta": 10000,
        "rope_scaling": {"factor": 16, "beta_fast": 32, "beta_slow": 1,
                         "original_max_position_embeddings": 512},
        "compress_rope_theta": 160000,
    },
}


def add_trellis(tensors, prefix, k, n, k2=4):
    assert k % 128 == 0 and n % 128 == 0
    tensors[prefix + ".trellis"] = ("I16", [k // 16, n // 16, 8 * k2])
    tensors[prefix + ".suh"] = ("F16", [k])
    tensors[prefix + ".svh"] = ("F16", [n])
    tensors[prefix + ".mul1"] = ("I32", [1])


def add_block(tensors, prefix, layer, experts, mixed=False, expert_k2=4, dense_dtype="F16"):
    c = CONFIG["text_config"]
    d, heads, hd = c["hidden_size"], c["num_attention_heads"], c["head_dim"]
    groups, olora = c["o_groups"], c["o_lora_rank"]
    qlora, width = c["q_lora_rank"], c["moe_intermediate_size"]
    world = 2
    for hc in ("hc_attn", "hc_ffn"):
        for part in ("fn", "scale", "base"):
            tensors[f"{prefix}.{hc}_{part}"] = ("F32", [4])
    tensors[prefix + ".attn_norm.weight"] = ("BF16", [d])
    tensors[prefix + ".ffn_norm.weight"] = ("BF16", [d])
    add_trellis(tensors, prefix + ".attn.wq_a", d, qlora)
    tensors[prefix + ".attn.q_norm.weight"] = ("BF16", [qlora])
    add_trellis(tensors, prefix + ".attn.wq_b", qlora, heads * hd)
    add_trellis(tensors, prefix + ".attn.wkv", d, hd)
    tensors[prefix + ".attn.kv_norm.weight"] = ("BF16", [hd])
    # BF16 source widened to F32 in the rank cache (Zig widenBFloat)
    tensors[prefix + ".attn.attn_sink"] = ("BF16", [heads])
    for g in range(groups):
        add_trellis(tensors, f"{prefix}.attn.wo_a.slice.{g}", heads // groups * hd, olora)
    if mixed:
        tensors[prefix + ".attn.wo_b.weight"] = (dense_dtype, [d, groups * olora])
    else:
        add_trellis(tensors, prefix + ".attn.wo_b", groups * olora, d)
    if layer in c["kv_source_layer_ids"]:
        if mixed:
            tensors[prefix + ".attn.compressor.wkv.weight"] = (dense_dtype, [hd, d])
        else:
            add_trellis(tensors, prefix + ".attn.compressor.wkv", d, hd)
        tensors[prefix + ".attn.compressor.norm.weight"] = ("BF16", [hd])
        if c["compress_ratios"][layer] > 1:
            if mixed:
                tensors[prefix + ".attn.compressor.wgate.weight"] = (dense_dtype, [hd, d])
            else:
                add_trellis(tensors, prefix + ".attn.compressor.wgate", d, hd)
    if layer in c["index_source_layer_ids"]:
        add_trellis(tensors, prefix + ".attn.indexer.wq_b", qlora,
                    c["index_n_heads"] * c["index_head_dim"])
        tensors[prefix + ".attn.indexer.weights_proj.weight"] = ("F32", [c["index_n_heads"]])
        if layer in c["kv_source_layer_ids"]:
            if mixed:
                tensors[prefix + ".attn.indexer.wk.weight"] = (dense_dtype, [c["index_head_dim"], hd])
            else:
                add_trellis(tensors, prefix + ".attn.indexer.wk", hd, c["index_head_dim"])
            tensors[prefix + ".attn.indexer.k_norm.weight"] = ("BF16", [c["index_head_dim"]])
    tensors[prefix + ".ffn.gate.weight"] = ("F16", [experts * d])
    tensors[prefix + ".ffn.gate.bias"] = ("F32", [experts])
    for e in range(experts + 1):
        ep = f"{prefix}.ffn.experts.{e}" if e < experts else prefix + ".ffn.shared_experts"
        k2 = expert_k2 if e < experts else 4
        add_trellis(tensors, ep + ".w1", d, width, k2)
        add_trellis(tensors, ep + ".w3", d, width, k2)
        if e == experts and mixed:
            tensors[ep + ".w2.weight"] = (dense_dtype, [d, width])
        else:
            add_trellis(tensors, ep + ".w2", width, d, k2)
    if layer in c["engram_layer_ids"]:
        hash_cols = (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"]
        full_k = hash_cols * c["engram_head_dim"]
        full_n = (c["hc_mult"] + 1) * d
        if mixed:
            tensors[prefix + ".engram.wkv.weight"] = (dense_dtype, [full_n, full_k])
        else:
            add_trellis(tensors, prefix + ".engram.wkv", full_k, full_n)
        tensors[prefix + ".engram.q_weight"] = ("F32", [full_n])
        tensors[prefix + ".engram.k_weight"] = ("F32", [full_n])


def make_tensors(mixed=False, expert_k2=4, dense_dtype="F16", markov="w12"):
    c = CONFIG["text_config"]
    d = c["hidden_size"]
    tensors = {}
    tensors["embed.weight"] = ("BF16", [c["vocab_size"], 8])
    tensors["norm.weight"] = ("BF16", [d])
    add_trellis(tensors, "head", d, c["vocab_size"])
    add_block(tensors, "layers.0", 0, c["n_routed_experts"], mixed, expert_k2, dense_dtype)
    add_block(tensors, "mtp.0", c["num_hidden_layers"], c["dspark_n_routed_experts"])
    taps = len(c["dspark_target_layer_ids"])
    add_trellis(tensors, "mtp.0.main_proj", taps * d, d)
    tensors["mtp.0.main_norm.weight"] = ("BF16", [d])
    tensors["mtp.0.norm.weight"] = ("BF16", [d])
    markov_shape = [c["vocab_size"], c["dspark_markov_rank"]]
    if markov == "w12":
        tensors["mtp.0.markov_head.markov_w1.weight"] = ("BF16", markov_shape)
        tensors["mtp.0.markov_head.markov_w2.weight"] = ("F16", markov_shape)
    else:
        tensors["mtp.0.markov_head.embed.weight"] = ("BF16", markov_shape)
        tensors["mtp.0.markov_head.head.weight"] = ("F16", markov_shape)
    tensors["mtp.0.confidence_head.proj.weight"] = ("BF16", [d])
    return tensors


def write_model(root: Path, tensors: dict):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(CONFIG))
    header, payload, offset = {}, [], 0
    for name in sorted(tensors):
        dtype, shape = tensors[name]
        size = math.prod(shape) * inv.DTYPE_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + size]}
        if name.endswith(".mul1"):
            payload.append(struct.pack("<I", inv.MUL1))
        else:
            payload.append(bytes(size))
        offset += size
    raw = json.dumps(header, separators=(",", ":")).encode()
    with (root / "model-00001-of-00001.safetensors").open("wb") as dst:
        dst.write(struct.pack("<Q", len(raw)))
        dst.write(raw)
        for block in payload:
            dst.write(block)


class StandardCheckpoint(unittest.TestCase):
    def test_standard_exl3_plan_and_inventory(self):
        tensors = make_tensors(mixed=False, markov="embed")
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            write_model(model, tensors)
            report = inv.inventory(model, None, include_plans=True)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["tensor_count"], len(tensors))
        self.assertEqual(set(report["k2_counts"]), {"4"})
        dtype_short = {"bfloat16": "BF16", "float16": "F16", "float32": "F32", "int16": "I16"}
        for rank in (0, 1):
            plan = report["ranks"][rank]
            entries = {e[0]: e for e in plan["entries"]}
            lo, hi = rank * 128, (rank + 1) * 128
            self.assertIn(f"layers.0.attn.wo_b|None|({lo}, {hi})|tr", entries)
            self.assertIn(f"layers.0.ffn.experts.0.w2|None|({lo}, {hi})|tr", entries)
            self.assertIn("mtp.0.markov_head.embed.weight|None", entries)
            self.assertIn("mtp.0.markov_head.head.weight|None", entries)
            self.assertFalse(any(key.endswith("|dense") for key in entries))
            # offsets are contiguous and the file size is the documented total
            cursor = 0
            for _, dtype, shape, offset, size in plan["entries"]:
                self.assertEqual(offset, cursor)
                self.assertEqual(size, math.prod(shape) * inv.DTYPE_BYTES[dtype_short[dtype]])
                cursor += size
            self.assertEqual(plan["data_bytes"], cursor)
            self.assertEqual(plan["rank_file_bytes"], cursor + plan["index_bytes"] + 16)

    def test_lock_counts_check_reports_locked_inventory(self):
        tensors = make_tensors(mixed=True, expert_k2=5)
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            write_model(model, tensors)
            report = inv.inventory(model, None, include_plans=True)
            lock = {"checkpoint": {"repository": "synthetic/mia", "revision": "0" * 40,
                                   "expected_k2_counts": report["k2_counts"],
                                   "expected_tensors": report["tensor_count"]}}
            locked = inv.inventory(model, lock, include_plans=True)
        self.assertTrue(locked["locked_inventory"])
        self.assertEqual(locked["k2_counts"], report["k2_counts"])


class MixedMiaCheckpoint(unittest.TestCase):
    def test_mixed_pack_dense_f16_plain_f32_and_markov_w12(self):
        tensors = make_tensors(mixed=True, expert_k2=5, dense_dtype="F16", markov="w12")
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            write_model(model, tensors)
            report = inv.inventory(model, None, include_plans=True)
        self.assertEqual(report["status"], "pass")
        self.assertGreater(report["k2_counts"].get("5", 0), 0)
        self.assertIn("4", report["k2_counts"])
        for rank in (0, 1):
            plan = report["ranks"][rank]
            entries = {e[0]: e for e in plan["entries"]}
            lo, hi = rank * 128, (rank + 1) * 128
            elo, ehi = rank * 256, (rank + 1) * 256
            expected_dense = {
                f"layers.0.attn.wo_b|None|({lo}, {hi})|dense": ("bfloat16", [256, 128]),
                f"layers.0.ffn.shared_experts.w2|None|({lo}, {hi})|dense": ("bfloat16", [256, 128]),
                "layers.0.attn.compressor.wkv|None|None|dense": ("bfloat16", [128, 256]),
                "layers.0.attn.compressor.wgate|None|None|dense": ("bfloat16", [128, 256]),
                "layers.0.attn.indexer.wk|None|None|dense": ("bfloat16", [128, 128]),
                f"layers.0.engram.wkv|None|({elo}, {ehi})|dense": ("bfloat16", [512, 256]),
            }
            for key, (dtype, shape) in expected_dense.items():
                self.assertIn(key, entries)
                entry = entries[key]
                self.assertEqual(entry[1], dtype)
                self.assertEqual(entry[2], shape)
                self.assertEqual(entry[4], math.prod(shape) * 2)
            # dense projections replaced their EXL3 parts
            self.assertNotIn("layers.0.attn.wo_b|None|(0, 128)|tr", entries)
            self.assertNotIn("layers.0.ffn.shared_experts.w2|None|(0, 128)|tr", entries)
            self.assertNotIn("layers.0.attn.compressor.wkv|None|None|tr", entries)
            self.assertNotIn("layers.0.attn.indexer.wk|None|None|tr", entries)
            self.assertNotIn("layers.0.engram.wkv|None|(0, 256)|tr", entries)
            # routed experts remain EXL3
            self.assertIn(f"layers.0.ffn.experts.0.w2|None|({lo}, {hi})|tr", entries)
            # Markov aliases resolve to canonical embed/head keys
            self.assertIn("mtp.0.markov_head.embed.weight|None", entries)
            self.assertIn("mtp.0.markov_head.head.weight|None", entries)
            self.assertEqual(entries["mtp.0.markov_head.embed.weight|None"][1], "bfloat16")
            self.assertEqual(entries["mtp.0.markov_head.head.weight|None"][1], "float16")
            self.assertNotIn("mtp.0.markov_head.markov_w1.weight|None", entries)
            self.assertNotIn("mtp.0.markov_head.markov_w2.weight|None", entries)
            # BF16 source widened to F32 in the rank plan
            sink = entries["layers.0.attn.attn_sink|torch.float32"]
            self.assertEqual(sink[1], "float32")
            self.assertEqual(sink[4], 4 * 4)

    def test_dense_bf16_source_is_accepted_and_widened_plain_f32(self):
        tensors = make_tensors(mixed=True, expert_k2=4, dense_dtype="BF16", markov="w12")
        # F16 source pinned to F32 must also be accepted (the existing plain conversion)
        tensors["layers.0.ffn.gate.bias"] = ("F16", [1])
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            write_model(model, tensors)
            report = inv.inventory(model, None, include_plans=True)
        plan = report["ranks"][0]
        entries = {e[0]: e for e in plan["entries"]}
        self.assertEqual(entries["layers.0.attn.compressor.wkv|None|None|dense"][2], [128, 256])
        self.assertEqual(entries["layers.0.ffn.gate.bias|torch.float32"][1], "float32")
        self.assertEqual(entries["layers.0.ffn.gate.bias|torch.float32"][4], 4)

    def test_tp1_mixed_plan(self):
        tensors = make_tensors(mixed=True, expert_k2=5, dense_dtype="F16", markov="w12")
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            write_model(model, tensors)
            report = inv.inventory(model, None, include_plans=True, world=1)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(len(report["ranks"]), 1)
        plan = report["ranks"][0]
        self.assertEqual(plan["world"], 1)
        entries = {e[0]: e for e in plan["entries"]}
        expected_dense = {
            "layers.0.attn.wo_b|None|(0, 256)|dense": [256, 256],
            "layers.0.ffn.shared_experts.w2|None|(0, 256)|dense": [256, 256],
            "layers.0.attn.compressor.wkv|None|None|dense": [128, 256],
            "layers.0.attn.compressor.wgate|None|None|dense": [128, 256],
            "layers.0.attn.indexer.wk|None|None|dense": [128, 128],
            "layers.0.engram.wkv|None|(0, 512)|dense": [512, 512],
        }
        for key, shape in expected_dense.items():
            self.assertIn(key, entries)
            self.assertEqual(entries[key][1], "bfloat16")
            self.assertEqual(entries[key][2], shape)
        self.assertIn("head|(0, 256)|None|tr", entries)
        self.assertIn("mtp.0.markov_head.embed.weight|None", entries)
        self.assertIn("mtp.0.markov_head.head.weight|None", entries)
        self.assertFalse(any(key.endswith("|dense") and "slice" in key for key in entries))


class MixedNegativeCases(unittest.TestCase):
    def _plan_error(self, mutate, rank=0, world=2):
        tensors = make_tensors(mixed=True, expert_k2=5, markov="w12")
        mutate(tensors)
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            write_model(model, tensors)
            if rank == 0 and world == 2:
                # call through the full inventory path for header/quant checks too
                inv.inventory(model, None, include_plans=True)
            else:
                raw = json.loads((model / "config.json").read_text())
                scanned, _ = inv.scan(model)
                inv.rank_plan(raw, scanned, rank, world)
        raise AssertionError("expected InputError")

    def test_wrong_dense_shape(self):
        def mutate(tensors):
            tensors["layers.0.attn.compressor.wkv.weight"] = ("F16", [256, 128])  # transposed
        with self.assertRaises(InputError):
            self._plan_error(mutate)

    def test_bad_dense_slice_bounds(self):
        def mutate(tensors):
            tensors["layers.0.attn.wo_b.weight"] = ("F16", [256, 64])
        with self.assertRaises(InputError):
            self._plan_error(mutate, rank=1, world=2)

    def test_wrong_dense_dtype(self):
        def mutate(tensors):
            tensors["layers.0.attn.compressor.wgate.weight"] = ("F32", [128, 256])
        with self.assertRaises(InputError):
            self._plan_error(mutate)

    def test_partial_markov_w1_without_w2(self):
        def mutate(tensors):
            del tensors["mtp.0.markov_head.markov_w2.weight"]
        with self.assertRaises(InputError):
            self._plan_error(mutate)

    def test_partial_embed_without_head(self):
        tensors = make_tensors(mixed=False, markov="embed")
        del tensors["mtp.0.markov_head.head.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            write_model(model, tensors)
            with self.assertRaises(InputError):
                inv.inventory(model, None, include_plans=True)

    def test_invalid_k2(self):
        def mutate(tensors):
            # the routed expert trellises get K2 = 9 (not in VALID_K2)
            for prefix in ("layers.0.ffn.experts.0.w1", "layers.0.ffn.experts.0.w2",
                           "layers.0.ffn.experts.0.w3"):
                dtype, shape = tensors[prefix + ".trellis"]
                tensors[prefix + ".trellis"] = (dtype, [shape[0], shape[1], 8 * 9])
        tensors = make_tensors(mixed=True, expert_k2=5, markov="w12")
        mutate(tensors)
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            write_model(model, tensors)
            with self.assertRaises(InputError):
                inv.inventory(model, None, include_plans=True)


if __name__ == "__main__":
    unittest.main()
