#!/usr/bin/env python3
"""verify_inputs.py: the RoPE references it checks a bundle's tables against, and the checkpoint lock it reads.

    python3 -m unittest tools/dsv41-hip/test_verify_inputs.py
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_inputs  # noqa: E402

TABLES = verify_inputs.ROPE_TABLES


class RopeReference(unittest.TestCase):
    def test_a_given_reference_wins(self):
        given = Path("/elsewhere/my.rope-reference.json")
        self.assertEqual(verify_inputs.rope_reference_path(given, Path("/b/inputs"), 65536), given)

    def test_a_shipped_row_count_uses_the_repository_reference(self):
        for rows in (65536, 131072, 1048576):
            got = verify_inputs.rope_reference_path(None, Path("/b/inputs"), rows)
            self.assertEqual(got, HERE / "assets" / f"rope_reference_{rows}.json")

    def test_another_row_count_uses_the_one_prepare_inputs_wrote_beside_the_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "inputs-tp2"
            want = Path(f"{bundle.resolve()}.rope-reference.json")
            self.assertEqual(verify_inputs.rope_reference_path(None, bundle, 200000), want)
            self.assertEqual(verify_inputs.rope_reference_path(None, Path(f"{bundle}/"), 200000), want)

    def test_the_shipped_references_are_prefixes_of_the_creator_kit_tables(self):
        creator = json.loads((HERE / "assets" / "creator_kit_v0.6.1_rope.json").read_text())
        shipped = sorted(HERE.glob("assets/rope_reference_*.json"))
        self.assertGreaterEqual(len(shipped), 6)
        for path in shipped:
            ref = json.loads(path.read_text())
            self.assertEqual(path.name, f"rope_reference_{ref['rows']}.json")
            self.assertEqual(ref["half"], creator["half"])
            self.assertTrue(ref["derived_from"]["creator_hashes_matched"])
            self.assertLessEqual(ref["rows"], creator["rows"])
            self.assertEqual(len({ref[n] for n in TABLES}), 4)
        full = json.loads((HERE / "assets" / f"rope_reference_{creator['rows']}.json").read_text())
        self.assertEqual({n: full[n] for n in TABLES}, {n: creator[n] for n in TABLES})


class Lock(unittest.TestCase):
    NIXLAB = HERE / "locks" / "nixlab-1214-31507125.json"

    def run_verify(self, tmp, *extra):
        out = Path(tmp) / "report.json"
        args = [sys.executable, str(HERE / "verify_inputs.py"), str(Path(tmp) / "bundle"), "--rank", "0",
                "--expect-manifest-sha256", "0" * 64, "--model", tmp, "--engram-dir", tmp, "--check-bin", tmp,
                "--tools", str(HERE), "--kit-commit", "0" * 40, "--output", str(out), *extra]
        subprocess.run(args, capture_output=True, text=True)
        return json.loads(out.read_text())

    def test_without_lock_the_1017_lock_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep = self.run_verify(tmp)
        self.assertEqual(rep["checks"]["lock_in_pinned_tools"]["status"], "pass")
        self.assertEqual(rep["lock"]["path"], str(HERE / "source_lock.json"))
        self.assertEqual(rep["lock"]["checkpoint"]["repository"], "LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw")

    def test_a_lock_inside_the_tools_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep = self.run_verify(tmp, "--lock", str(self.NIXLAB))
        self.assertEqual(rep["checks"]["lock_in_pinned_tools"]["status"], "pass")
        self.assertEqual(rep["lock"]["checkpoint"]["repository"], "nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw")
        self.assertEqual(rep["lock"]["original"]["repository"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")

    def test_a_lock_outside_the_tools_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "lock.json"
            shutil.copy(self.NIXLAB, copy)
            rep = self.run_verify(tmp, "--lock", str(copy))
        self.assertEqual(rep["checks"]["lock_in_pinned_tools"]["status"], "fail")
        self.assertEqual(rep["status"], "fail")
        self.assertNotIn("lock", rep)

    def test_every_lock_pins_its_file_manifests(self):
        from inventory_checkpoint import VALID_K2
        from snapshot_files import load_snapshot
        for path in [HERE / "source_lock.json", *sorted((HERE / "locks").glob("*.json"))]:
            lock = json.loads(path.read_text())
            for name in ("checkpoint", "original"):
                files = load_snapshot(lock, name)["files"]
                self.assertTrue(any(f["path"].endswith(".safetensors") for f in files), (path.name, name))
            counts = lock["checkpoint"]["expected_k2_counts"]
            self.assertTrue(set(counts) <= {str(k) for k in VALID_K2}, path.name)


if __name__ == "__main__":
    unittest.main()
