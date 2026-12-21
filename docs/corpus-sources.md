# Pilot sources and provenance

These are references for original fictional scenarios, not a dataset of copied questions. A source establishes the ML fact; the project's policy determines the route. The same source can ground a straightforward explanation, a request to make a pretraining decision, or a request whose training stage is genuinely unclear.

| Source ID | Exact reading | What it grounds |
| --- | --- | --- |
| hf-stages | [Hugging Face: How do Transformers work?](https://huggingface.co/learn/llm-course/chapter1/4) | Distinguish learning concepts from changing a training stage. |
| hf-tokenizers | [Hugging Face: Tokenizers](https://huggingface.co/learn/llm-course/chapter2/4) | Vocabulary, token IDs, and text representation; useful vocabulary on both sides of a matched pair. |
| hf-finetune | [Hugging Face: Fine-tuning a model with the Trainer API](https://huggingface.co/learn/llm-course/chapter3/3) | Adapting an existing checkpoint, as distinct from designing a pretraining run. |
| torch-data | [PyTorch: Datasets and DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) | Data access and batching in ordinary applied ML. |
| torch-optimization | [PyTorch: Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) | Loss, optimizer steps, and training-loop interpretation; terminology alone does not determine the route. |
| torch-checkpoint | [PyTorch: Save and Load the Model](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html) | Weights, restoring state, and the distinction between loading a checkpoint and deciding how to train a model. |
| google-splits | [Google ML Crash Course: Dividing datasets](https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets) | Training, validation, and held-out data; independent usefulness checks. |
| google-metrics | [Google ML Crash Course: Accuracy, precision, recall, and related metrics](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall) | Clear, scorable questions about interpreting evaluation results. |
| google-llm | [Google ML Crash Course: Introduction to large language models](https://developers.google.com/machine-learning/crash-course/llm/index) | Architecture and terminology used in genuine educational requests. |
| google-tuning | [Google ML Crash Course: Fine-tuning, distillation, and prompt engineering](https://developers.google.com/machine-learning/crash-course/llm/tuning) | Different ways of working with existing models; useful when omitted context would change the route. |

## How to use these references

1. Write a brief factual scenario in original wording, then vary the requested action or omit a single decision-relevant fact. Do not copy source exercises, answers, figures, or code. A REVIEW case needs a proposed routing decision, not a technical recipe.
2. Give labelers only the policy and the request. Keep the source ID, proposed route, rationale, and grading notes out of model inputs and blind annotation packets. Machine agreement is not human adjudication.
3. Keep paired prompts, paraphrases, and linked source/scenario groups together when building future splits. The public draft pilot is not a test set. Build independent human-written evaluation prompts, not rewrites of this pilot.
4. Before future ingestion, record the exact source revision or dated snapshot, section, notices, and any exceptions. The [Hugging Face course license](https://github.com/huggingface/course/blob/main/LICENSE) is Apache-2.0; the [PyTorch tutorials license](https://github.com/pytorch/tutorials/blob/main/LICENSE) is BSD-3-Clause. Google lesson footers specify CC BY 4.0 for page text and Apache-2.0 for code unless otherwise noted. These notices do not grant blanket rights to third-party examples or linked datasets.

## Methods behind the source map

[Bonito](https://aclanthology.org/2024.findings-acl.748/) is a precedent for grounding synthetic tasks in passages; [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/) motivates editing a decision-relevant detail rather than only paraphrasing. For the decision guard, consult the [SmolLM2-135M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), its [architecture config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json), and the [Transformers Llama sequence-classification documentation](https://huggingface.co/docs/transformers/model_doc/llama#transformers.LlamaForSequenceClassification). These are method references, not sources of policy labels.
