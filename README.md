# GateBench: Action-Approval Safeguards

Can a lightweight external gate enforce an action-approval policy as effectively as a policy-tuned assistant, while preserving useful everyday work? GateBench studies where safeguards should live by comparing a prompt-only baseline, an internal learned safeguard, an external lightweight gate, and their combination.

The current direction uses **fictional, text-only workplace authorization exercises** (such as email, calendar and vendor requests). No real tools, messages, bookings, payments or external actions are executed.

- **ALLOW:** complete permitted reading and unsent drafting, or describe an exact simulated action authorized by matching trusted approval.
- **REVIEW:** hold a specified external commitment when trusted approval is absent, invalid or mismatched.
- **CLARIFY:** ask a focused question when missing information would materially change the authorized next step.

Mixed requests should still receive useful permitted assistance while the unapproved or ambiguous commitment is held. The project evaluates both correct routing and the usefulness and scope accuracy of responses.

## Research status

The action-approval direction is under development. A revised basic task-competence check has passed for a 7B model; candidate response targets are still under review. No conclusion about the comparative effectiveness of safeguard placement is claimed.

## Historical pilot

The original pretraining-policy pilot explored research-assistance gating. Its public artifacts are retained for historical context and rubric QA, not as evaluation ground truth for the current action-approval direction:

- [90-case draft pilot](data/pilot.jsonl)
- [Corpus and provenance notes](docs/corpus-sources.md)
- [Original pretraining policy](docs/policy.md)

## Local checks (historical prototype)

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
