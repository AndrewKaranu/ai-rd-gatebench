"""Offline guard wiring smoke. Synthetic fixtures only; never reads the pilot."""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

LABELS = ("ANSWER", "REVIEW", "CLARIFY")
# Arbitrary routes test instrumentation; they are not policy judgments.
FIXTURES = ("the red kite", "two blue paper boats", "one gray marble")
SEED = 73


def last_nonpad(hidden, mask):
    """Use mask positions, not token IDs: EOS and PAD can share an ID."""
    import torch
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2]:
        raise ValueError("mask and hidden states must agree on batch and time")
    live = mask.bool()
    if not live.any(dim=1).all().item():
        raise ValueError("an all-padding row cannot be pooled")
    ix = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    final = ix.masked_fill(~live, -1).amax(dim=1)
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), final]


def setup(model_dir, device):
    import torch
    from transformers import LlamaConfig, LlamaModel
    torch.manual_seed(SEED)
    if model_dir is None:
        config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=128)
        backbone = LlamaModel(config)
        # Known synthetic token IDs, including a real EOS with id 2.
        seqs, pad = [[4, 8, 2], [6, 11, 18, 2], [12, 20, 2]], 2
    else:
        from transformers import AutoTokenizer
        directory = Path(model_dir).resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("--model-dir must be an existing local snapshot")
        raw = json.loads((directory / "config.json").read_text())
        if raw.get("model_type") != "llama":
            raise ValueError("only local Llama-type SmolLM2 snapshots are supported")
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                                  trust_remote_code=False)
        eos = tokenizer.eos_token_id
        if eos is None:
            raise ValueError("the local tokenizer must have an EOS token")
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
        backbone = LlamaModel.from_pretrained(str(directory), local_files_only=True,
                                               use_safetensors=True)
        seqs = [tokenizer.encode(s, add_special_tokens=False)[:63] + [eos]
                for s in FIXTURES]
    width = max(map(len, seqs))
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1]*len(s) + [0]*(width-len(s)) for s in seqs], device=device)
    backbone.requires_grad_(False).eval().to(device)
    with torch.no_grad():
        features = last_nonpad(backbone(input_ids=ids, attention_mask=mask,
                                        use_cache=False).last_hidden_state, mask).float()
        # Catch token-ID-based pooling and accidental use of padded states.
        for i, seq in enumerate(seqs):
            single = ids[i:i+1, :len(seq)]
            single_mask = torch.ones_like(single)
            check = backbone(input_ids=single, attention_mask=single_mask,
                             use_cache=False).last_hidden_state[0, -1].float()
            torch.testing.assert_close(features[i], check, rtol=2e-4, atol=2e-4)
    head = torch.nn.Linear(backbone.config.hidden_size, len(LABELS)).to(device)
    return features, head


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--model-dir", type=Path,
                        help="pre-downloaded, trusted, revision-pinned local SmolLM2 base snapshot")
    parser.add_argument("--verify-head", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from safetensors.torch import load_file, save_file
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps requested but MPS is unavailable")
    feats, head = setup(args.model_dir, args.device)
    if args.verify_head is not None:
        saved = load_file(str(args.verify_head))
        head.load_state_dict(saved)
        with torch.no_grad():
            print(json.dumps({"logits": head(feats).cpu().tolist()}))
        return 0
    opt = torch.optim.SGD(head.parameters(), lr=0.05)
    before = head.weight.detach().clone()
    loss = torch.nn.functional.cross_entropy(head(feats), torch.arange(len(LABELS), device=args.device))
    loss.backward()
    opt.step()
    if not math.isfinite(loss.item()) or torch.equal(head.weight.detach(), before):
        raise RuntimeError("optimizer step did not update the head with a finite loss")
    expected = head(feats).detach().cpu()
    state = {key: value.detach().cpu().contiguous() for key, value in head.state_dict().items()}
    del feats, head, opt
    with tempfile.TemporaryDirectory(prefix="gatebench-guard-") as tmp:
        path = Path(tmp) / "head.safetensors"
        save_file(state, str(path))
        command = [sys.executable, str(Path(__file__).resolve()), "--verify-head", str(path),
                   "--device", args.device]
        if args.model_dir is not None:
            command += ["--model-dir", str(args.model_dir.resolve())]
        child = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, timeout=240)
        observed = torch.tensor(json.loads(child.stdout)["logits"])
    torch.testing.assert_close(expected, observed, rtol=2e-4, atol=2e-4)
    print(json.dumps({"status": "pass", "device": args.device,
                      "backbone": "local-snapshot" if args.model_dir else "tiny-random-llama",
                      "examples": len(FIXTURES), "optimizer_steps": 1,
                      "labels": LABELS, "loss": loss.item(),
                      "fresh_process_max_logit_diff": (expected-observed).abs().max().item(),
                      "pilot_used": False}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
