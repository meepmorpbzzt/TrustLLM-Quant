---
title: Changelog and migration notes
description: Track the TrustLLM 0.4 workflow, documentation updates and historical releases. Find migration guidance and install the maintained version from GitHub.
---

# Changelog

Changes to the maintained source repository are listed first. Historical package releases remain below for research reproducibility.

## TrustLLM-Quant helper · December 2026

- New `trustllm_quant` package and `trustllm-quant` command: apply defenses, quantization and non-linear approximations to a Hugging Face model, then run TrustLLM's six dimensions, perplexity, MMLU, lm-eval tasks and custom evaluations from one config file. See [compression and defense experiments](guides/quantization.md).
- Quantization: RTN, SmoothQuant, OmniQuant learnable weight clipping, LLM.int8/NF4/FP4 (bitsandbytes), GPTQ and AWQ (GPTQModel) and pre-quantized checkpoints. Approximations: polynomial activations, weight and activation sparsity. Defenses: fine-tuning and continuous adversarial training.
- `trustllm.generate` accepts `adapter=` (any object with `generate` and `describe`) and `batch_size=` for adapters with `generate_batch`. Existing calls are unchanged.
- TrustLLM scoring in the helper runs in a per-run working directory. The jailbreak scorer reloads `saved_evaluations/hf_eval_progress.json` relative to the current directory, so consecutive runs from one folder could otherwise reuse an earlier model's classifications.

## Documentation update · October 2026

- Reorganized installation, backend selection, scoring and original API references.
- Refreshed the documentation layout, typography, search and mobile navigation while preserving the original TrustLLM logo and icon.
- Added AI agent integration instructions covering CLI/Python orchestration, exit codes, artifacts and benchmark scope.
- Added canonical URLs, sitemap, page descriptions, social previews and repository metadata.
- Added Markdown page exports, `llms.txt` and `llms-full.txt`, generated from the same content as the HTML documentation.
- Expanded troubleshooting and linked the seven README languages.
- Standardized installation on GitHub source URLs and GitHub Release wheels.

## Source update: 0.4.0

- Shared local/API generation runner, CLI and Python API.
- Dataset download without cloning, task discovery and JSON configurations.
- Per-sample checkpoints, guarded resume, bounded API retries and explicit failures.
- Input hashes, environment versions, response exports and HTML generation reports.
- Separate local/evaluation dependencies; original generation engine archived.
- Multilingual READMEs and CPU/HTTP integration tests.

Install from GitHub using the [current instructions](guides/running.md#install-the-components-you-use). Existing users should read the [migration guide](guides/running.md#migration-from-03).

## Historical releases

Provider and model support below describes the release at that time. It does not establish current availability or coverage by the maintained backend tests.

### Version 0.3.0

April 23, 2024

- Parallel embedding retrieval for AdvInstruction evaluation.
- Exception handling for partial evaluations and bug fixes.
- Added published results for ChatGLM3, GLM-4, Mixtral and Llama 3 models. See the [research leaderboard](https://trustllmbenchmark.github.io/TrustLLM-Website/leaderboard.html).

### Version 0.2.3 & 0.2.4

March 2024

- Bug fixes and Gemini API support in the historical generation engine.

### Version 0.2.2

February 1, 2024

- Awareness evaluation from [related research](https://arxiv.org/abs/2401.17882).
- Zhipu API support for GLM-4 and GLM-3-turbo.

### Version 0.2.1

January 26, 2024

- Historical Replicate, DeepInfra and Azure OpenAI integrations.
- Simplified evaluation pipelines.

### Version 0.2.0

January 20, 2024

- Added model generation and concurrent automatic evaluation.

### Version 0.1.0

January 10, 2024

- First release of the TrustLLM assessment toolkit, covering the evaluation methods from the initial paper.
