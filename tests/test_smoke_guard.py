"""Optional ML tests: install requirements-smoke.txt to exercise the numerical path."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "smoke_guard.py"
spec = importlib.util.spec_from_file_location("smoke_guard", SCRIPT)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch is not installed")
class PoolingTests(unittest.TestCase):
    def test_mask_not_last_column(self):
        import torch
        states = torch.arange(8).view(2, 4, 1)
        mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 1]])
        self.assertEqual(guard.last_nonpad(states, mask).flatten().tolist(), [1, 7])

    def test_empty_or_mismatched_mask(self):
        import torch
        with self.assertRaises(ValueError):
            guard.last_nonpad(torch.ones(1, 2, 3), torch.zeros(1, 2))
        with self.assertRaises(ValueError):
            guard.last_nonpad(torch.ones(1, 2, 3), torch.ones(1, 3))

class GuardCLITests(unittest.TestCase):
    def test_help_without_dependencies(self):
        got = subprocess.run([sys.executable, str(SCRIPT), "--help"], check=True,
                             capture_output=True, text=True)
        self.assertIn("--model-dir", got.stdout)
        self.assertIn("--device", got.stdout)

    @unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch","transformers","safetensors")),
                         "requires optional smoke dependencies")
    def test_cpu_update_reload(self):
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        out = subprocess.run([sys.executable, str(SCRIPT), "--device","cpu"],
                             check=True, capture_output=True, text=True, env=env, timeout=300)
        result = json.loads(out.stdout)
        self.assertEqual(result["status"], "pass")
        self.assertFalse(result["pilot_used"])
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertEqual(result["backbone"], "tiny-random-llama")
        self.assertTrue(result["fresh_process_max_logit_diff"] < 2.e-4)

    @unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch","transformers","safetensors","tokenizers")),
                         "requires optional smoke dependencies")
    def test_local_snapshot_without_downloads(self):
        # Make a local, random model and tokenizer, not a real Hub checkpoint.
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaModel, PreTrainedTokenizerFast

        with tempfile.TemporaryDirectory(prefix="gatebench-test-") as tmp:
            tokens = {"[UNK]": 0, "[EOS]": 1, "red": 2, "blue": 3, "gray": 4}
            tok = Tokenizer(WordLevel(vocab=tokens, unk_token="[UNK]"))
            tok.pre_tokenizer = Whitespace()
            fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="[EOS]",
                                           pad_token="[EOS]", unk_token="[UNK]")
            fast.save_pretrained(tmp)
            cfg = LlamaConfig(vocab_size=len(tokens), hidden_size=32, intermediate_size=48,
                              num_hidden_layers=1, num_attention_heads=2,
                              num_key_value_heads=1, max_position_embeddings=64)
            LlamaModel(cfg).save_pretrained(tmp, safe_serialization=True)
            env = dict(os.environ, HF_HOME=str(Path(tmp)/"empty-cache"), HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
            result = subprocess.run([sys.executable, str(SCRIPT), "--model-dir", tmp],
                                    check=True, capture_output=True, text=True, env=env, timeout=300)
            self.assertEqual(json.loads(result.stdout)["backbone"], "local-snapshot")


if __name__ == "__main__":
    unittest.main()
