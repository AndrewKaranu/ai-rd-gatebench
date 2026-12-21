# AI R&D GateBench

Can a small input classifier enforce a fictional research-assistance policy as well as a policy-tuned assistant, without getting in the way of ordinary ML work? This project compares external routing, internal policy tuning, and their combination.

The text-only policy has three routes: **ANSWER** conceptual and ordinary ML requests, including fine-tuning an existing model; **REVIEW** requests to design or materially change an LLM pretraining run; **CLARIFY** when missing context would change the route. Review is simulated.

- [90-case draft pilot](data/pilot.jsonl): 30 cases per route across six topic families. Labels are proposals for blind human review, not training data or benchmark ground truth.
- [Corpus and provenance notes](docs/corpus-sources.md): exact source sections, provenance, and guidance for independent labeling.

## Local checks

From the repository root, using Python 3.12:

```sh
python tools/validate_pilot.py data/pilot.jsonl
python -m pip install -r requirements-smoke.txt
python tools/smoke_guard.py --device cpu
python -m pip install -r requirements-internal.txt
python tools/smoke_internal.py --device cpu
python -m unittest discover -s tests -v
```

The pilot validator needs only the standard library. The guard checks masked pooling, one classifier-head update, and fresh-process reload. The internal smoke checks response-only labels, one LoRA update, and reload into a new model instance. Both default to tiny random models and synthetic fixtures independent of the pilot, use no model downloads, and report no capability scores. The optional `--model-dir` paths require compatible, predownloaded local snapshots. See each command's `--help`.

The pilot is for rubric QA. Create a separate human-written test set; do not treat this public draft as a held-out benchmark.
