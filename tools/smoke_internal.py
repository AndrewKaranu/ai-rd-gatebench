"""Offline response-only LoRA smoke. No benchmark cases, Hub downloads, or capability scores.

Default: tiny random Qwen2 + toy tokenizer, one CPU update. --model-dir accepts an
already downloaded Qwen2-compatible local model with a real chat template. Models
and adapters stay local; temporary checkpoints are removed when this script exits.
Local mode uses the checkpoint dtype, not 4-bit QLoRA; memory fit is not guaranteed.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile


def response_labels(prefix, full, eos):
    """Refuse templates which change prior tokens or contain no answer content."""
    prefix, full = list(prefix), list(full)
    if not prefix or full[:len(prefix)] != prefix:
        raise ValueError("Cannot isolate the response: rendered token prefixes differ.")
    suffix = full[len(prefix):]
    if not suffix or not any(i != eos for i in suffix):
        raise ValueError("Rendered response is empty.")
    return [-100] * len(prefix) + suffix


def render(tokenizer, question, answer):
    user = [{"role": "user", "content": question}]
    with_answer = user + [{"role": "assistant", "content": answer}]
    def ids(messages, generation):
        out = tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=generation, return_dict=False)
        return list(out)
    prefix, full = ids(user, True), ids(with_answer, False)
    labels = response_labels(prefix, full, tokenizer.eos_token_id)
    # Verify even a template which emits role markers/trailing whitespace
    # actually retained this fixture's assistant answer.
    decoded = tokenizer.decode(full[len(prefix):], skip_special_tokens=True)
    if answer not in decoded:
        raise ValueError("Assistant answer not recoverable from supervised suffix.")
    return full, labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Existing local Qwen2 weights + tokenizer; no download.")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args(argv)
    if args.model_dir is not None and not args.model_dir.is_dir():
        parser.error("--model-dir must be an existing directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import (AutoConfig, AutoTokenizer, PreTrainedTokenizerFast,
                              Qwen2Config, Qwen2ForCausalLM)
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    device = torch.device(args.device)
    if (args.device == "cuda" and not torch.cuda.is_available()) or (
            args.device == "mps" and not torch.backends.mps.is_available()):
        parser.error("Requested device is not available; no fallback.")
    torch.manual_seed(131)
    torch.set_num_threads(1)
    if args.model_dir is None:
        vocab = ["[UNK]", "[EOS]", "user", "assistant", "What", "color", "is", "grass?", "green"]
        raw = Tokenizer(WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
        raw.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]")
        tokenizer.chat_template = ("{% for m in messages %}{{ m['role'] ~ ' ' ~ m['content'] ~ ' ' "
                                   "~ eos_token ~ ' ' }}{% endfor %}{% if add_generation_prompt %}assistant "
                                   "{% endif %}")
        config = Qwen2Config(vocab_size=len(vocab), hidden_size=24, intermediate_size=48,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                             max_position_embeddings=96, eos_token_id=1, bos_token_id=None)
        def build():
            torch.manual_seed(131)
            return Qwen2ForCausalLM(config).to(device)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True,
                                                  trust_remote_code=False)
        config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True,
                                            trust_remote_code=False)
        if config.model_type != "qwen2" or not tokenizer.chat_template:
            parser.error("A local Qwen2 checkpoint with a chat template is required.")
        def build():
            return Qwen2ForCausalLM.from_pretrained(args.model_dir, config=config,
                local_files_only=True, use_safetensors=True, torch_dtype="auto").to(device)

    ids, labels = render(tokenizer, "What color is grass?", "green")
    x = torch.tensor([ids], device=device)
    y = torch.tensor([labels], device=device)
    mask = torch.ones_like(x)
    config.use_cache = False
    model = get_peft_model(build(), LoraConfig(task_type=TaskType.CAUSAL_LM, r=2, lora_alpha=4,
                                              target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in k for k in trainable):
        raise RuntimeError("Expected trainable adapter weights only.")
    before = {k: p.detach().clone() for k, p in trainable.items()}
    opt = torch.optim.AdamW(trainable.values(), lr=0.01)
    model.train()
    loss = model(input_ids=x, attention_mask=mask, labels=y).loss
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite fixture loss")
    loss.backward()
    opt.step()
    if not any((p.detach() != before[k]).any().item() for k,p in trainable.items()):
        raise RuntimeError("No adapter parameter changed.")
    model.eval()
    with torch.no_grad():
        expected = model(input_ids=x, attention_mask=mask).logits.detach().float().cpu()
    with tempfile.TemporaryDirectory(prefix="gatebench-sft-") as tmp:
        model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
        del model, opt, trainable, before, loss
        if args.device == "cuda":
            torch.cuda.empty_cache()
        loaded = PeftModel.from_pretrained(build(), tmp, local_files_only=True).eval()
        with torch.no_grad():
            actual = loaded(input_ids=x, attention_mask=mask).logits.detach().float().cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    print(json.dumps(dict(mode="tiny-random" if args.model_dir is None else "local-qwen2",
                          device=args.device, steps=1, masked=sum(t == -100 for t in labels),
                          supervised=sum(t != -100 for t in labels), reload_parity=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
