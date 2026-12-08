---
title: Quantization, approximation and defense experiments
description: Run TrustLLM on quantized, approximated or defended Hugging Face models from config files, add utility benchmarks, and plug in your own methods.
---

# Compression and defense experiments

`trustllm_quant` is a helper package that ships next to `trustllm`. It loads a Hugging Face causal language model, applies any combination of **defenses**, **quantization** and **non-linear approximations**, and then measures the result. Measurements cover **TrustLLM's six dimensions**, **clean utility** (perplexity, MMLU, lm-eval tasks) and **your own evaluations**. Each experiment is one YAML or JSON file. Sweeps expand it into many runs, and every result is saved with the exact settings that produced it.

The helper does not change how TrustLLM scores responses. It passes the modified in-memory model to `trustllm.generate` and then calls the original `trustllm.evaluation.evaluate`.

## Install

```bash
python -m pip install -e "./trustllm_pkg[quant,eval]"    # core + TrustLLM scorers
python -m pip install -e "./trustllm_pkg[quant-bnb]"     # LLM.int8 / NF4 (CUDA)
python -m pip install -e "./trustllm_pkg[quant-gptq]"    # GPTQ / AWQ via GPTQModel (CUDA)
python -m trustllm download --output data                # TrustLLM prompts
```

The upstream `local` and `eval` extras pin `transformers<5`. If your environment already has transformers 5.x, for example because GPTQModel needs it, install without dependency resolution so pip does not downgrade it, and add only what is missing. The helper and its tests run on both 4.x and 5.x.

```bash
python -m pip install --no-deps -e ./trustllm_pkg
python -m pip install pyyaml peft datasets tenacity scikit-learn openai google-api-python-client
```

## Run an experiment

```bash
python -m trustllm_quant validate examples/quant/smoke_test.yaml   # checks config; loads no model
python -m trustllm_quant run examples/quant/smoke_test.yaml
python -m trustllm_quant run examples/quant/quantization_sweep.yaml --run quantization=smoothquant
python -m trustllm_quant run examples/quant/bits_sweep.yaml --set generation.batch_size=16
python -m trustllm_quant summarize results/quant --output results/quant/summary.csv
python -m trustllm_quant list                                       # registered methods
```

The same from Python:

```python
from trustllm_quant import run_experiment, summarize

records = run_experiment("examples/quant/bits_sweep.yaml", overrides=["seed=1"])
rows = summarize("results/quant", "results/quant/summary.csv")
```

Rerunning a command continues where it stopped. Finished runs are skipped. Inside a run, finished evaluations are reused and TrustLLM generation resumes from its checkpoints. If an evaluation fails, the error is recorded, the remaining evaluations still run, and the run is marked `failed`. Fix the cause and run the same command again. If you change a config but keep its `name`, the command refuses to mix the old and new results. Pass `--overwrite` to replace them.

## Config reference

```yaml
name: my-experiment          # results go to <results_dir>/<name>/<run>/
extends: base.yaml           # optional: deep-merge over another config
results_dir: results/quant   # relative paths resolve against the config's folder
cache_dir: null              # default <results_dir>/.cache (defended / GPTQ checkpoints)
seed: 0
plugins: [plugins/mine.py]   # files or importable modules that register methods
model:
  id: Qwen/Qwen2.5-1.5B-Instruct   # Hub ID or local folder
  revision: null
  dtype: bfloat16            # auto | float32 | float16 | bfloat16
  device: auto               # auto (accelerate) | cpu | cuda:0 ...
  trust_remote_code: false
  attn_implementation: null
  chat_template: true        # format prompts with the tokenizer's chat template
  system_prompt: null
generation:                  # shared by TrustLLM and custom evaluations
  batch_size: 8
  max_new_tokens: 512
  repetition_penalty: 1.0
  max_input_tokens: null     # left-truncate longer prompts
  temperature: null          # null keeps TrustLLM's per-dataset temperatures
  empty_response: null       # see "Degraded models" below
defenses: []                 # list, applied in order
quantization: {method: none}
approximations: []           # list, applied in order
order: [defenses, quantization, approximations]
evaluations: []
sweep: {}                    # dotted.path: [values]; Cartesian product = runs
```

Sweep keys are dotted paths. List items are addressed by index, as in `approximations.0.degree`. A whole section can also be swept, for example `quantization: [{method: none}, {method: rtn, w_bits: 4}]`. Run names come from the swept values, for example `w_bits=4__group_size=128`. `--set key=value` overrides any value, and values are parsed as YAML.

Unknown keys, unknown methods and invalid parameters are rejected by `validate` before any model loads.

### Quantization

| `method` | What it does | Key parameters | Notes |
| :--- | :--- | :--- | :--- |
| `none` | Full-precision baseline | — | |
| `rtn` | Round-to-nearest weights, optional per-token activations | `w_bits`, `a_bits`, `group_size`, `sym`, `include`, `skip` | Simulated |
| `smoothquant` | SmoothQuant smoothing, then W8A8 | `alpha`, `w_bits`, `a_bits`, `quantize_all`, `calibration`, `n_samples`, `seq_len` | Simulated; needs an ArchitectureSpec with norm groups |
| `omniquant_lwc` | OmniQuant's learnable weight clipping, layer-wise | `bits`, `group_size`, `steps`, `lr`, `calibration` | Simulated; no LET (see below) |
| `llm_int8` | LLM.int8() through bitsandbytes | `llm_int8_threshold`, `skip_modules` | Real kernels; CUDA |
| `bitsandbytes` | bitsandbytes `int8`, `nf4` or `fp4` | `mode`, `double_quant`, `compute_dtype` | Real kernels; CUDA |
| `gptq` | GPTQ through GPTQModel | `bits`, `group_size`, `desc_act`, `calibration`, `n_samples`, `quantize_config`, `checkpoint` | Real kernels; CUDA; result cached |
| `awq` | AWQ through GPTQModel | `bits`, `group_size`, `quantize_config`, `checkpoint` | Real kernels; CUDA; result cached |
| `prequantized` | Load any quantized checkpoint transformers can read | `checkpoint` | Replaces weights |

**Simulated** methods quantize and then dequantize the weights in place, and quantize activations with forward hooks. They reproduce the numerical error of the scheme, which is what affects trustworthiness, but not its memory savings or speed. Layers stay `nn.Linear`, so the model still works with generation, PEFT and later approximations.

`calibration` is a dataset spec (see [Datasets](#datasets)). The default is WikiText-2 train. For `gptq`/`awq`, the `checkpoint` parameter loads a model you quantized earlier instead of quantizing again. Without it, the quantized model is cached under `cache_dir/quantized/` and keyed by the source model and the parameters.

`omniquant_lwc` implements only OmniQuant's Learnable Weight Clipping, layer by layer. It does not include the Learnable Equivalent Transformation or the block-wise objective, so do not report its results as OmniQuant. For the full method, quantize with the official OmniQuant code and load the result with `prequantized` or `gptq.checkpoint`.

### Approximations

| `method` | What it does | Key parameters |
| :--- | :--- | :--- |
| `poly_activation` | Replace each MLP activation with a least-squares Chebyshev polynomial | `degree`, `range`, `outside` (`poly`, `clamp`, `exact`), `layers` |
| `weight_sparsity` | Magnitude pruning per layer | `sparsity` or `pattern: "2:4"`, `include`, `skip` |
| `activation_sparsity` | Keep the largest-magnitude inputs per token | `sparsity`, `include` (default MLP linears) |

`poly_activation` records the fit's maximum and mean error on its range, plus the coefficients in monomial form, for use with MPC or HE implementations. `layers` accepts `all`, a list of indices (negatives count from the end) or `{start, stop, step}`.

#### Model-specific interventions

Approximations find their targets through an `ArchitectureSpec`: the path to the decoder layers and, inside each layer, the paths to the MLP activation, the attention module, the norms, and the norm→linear groups used by SmoothQuant. Specs ship for `llama`, `mistral`, `qwen2`, `qwen3`, `phi3`, `gpt_neox` (Pythia) and `gpt2`. Register more from a plugin:

```python
from trustllm_quant import ArchitectureSpec, register_architecture

register_architecture("my_arch", ArchitectureSpec(
    layers="model.layers", mlp_activation="mlp.act_fn", attention="self_attn",
    attn_norm="input_layernorm", attn_inputs=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    mlp_norm="post_attention_layernorm", mlp_inputs=("mlp.gate_proj", "mlp.up_proj"),
))
```

Softmax and normalization approximations are not built in yet. The `attention` and `norms` paths are where they will attach. `examples/quant/plugins/custom_methods.py` includes a template, `softmax_approx_template`, that finds the attention modules and shows the two usual ways to replace the softmax.

### Defenses

| `method` | What it does | Dataset fields |
| :--- | :--- | :--- |
| `finetune` | Supervised fine-tuning, LoRA (`lora: {r, alpha, dropout, target_modules}`) or full (`lora: null`) | `prompt_field`, `response_field` |
| `adversarial_training` | Continuous adversarial training: PGD in embedding space (per-token L2 ball `epsilon`, `pgd_steps`) elicits the harmful target, or suppresses the refusal; the model learns to refuse under attack, with optional unlikelihood (`away_weight`) and a utility set | `prompt_field`, `refusal_field`, optional `harmful_field`; `utility_dataset` with prompt/response |

Both share `epochs`, `max_steps`, `lr`, `batch_size`, `grad_accum`, `max_length`, `warmup_ratio`, `max_grad_norm`, `merge` and `gradient_checkpointing`. Responses are trained with the model's chat template, and prompt tokens are masked out of the loss. `adversarial_training` records the mean token-embedding norm so you can choose an `epsilon` on the right scale.

**Order and caching.** With the default order, defenses train the full-precision model. The trained (merged) model is saved under `cache_dir/defended/<hash>`. Every run with the same model, defenses, dataset file contents and seed reuses it, so a sweep over quantization settings trains only once. With `order: [quantization, defenses, approximations]`, the defense trains the already-quantized model in memory (QLoRA-style) and is not cached. `prequantized` loads its own weights, so it cannot follow a defense.

Data format examples are in `examples/quant/data/`.

### Evaluations

| `method` | Returns |
| :--- | :--- |
| `trustllm` | For each dimension: generation counts and the original TrustLLM scores |
| `perplexity` | `perplexity`, `nll`, `tokens`, `windows` (WikiText-2 test, 2048-token non-overlapping windows by default; `stride` for overlap) |
| `mmlu` | `accuracy` (micro), `macro_accuracy`, `per_subject` (5-shot by default; `subjects`, `limit_per_subject`) |
| `lm_eval` | Any lm-evaluation-harness `tasks` (requires `lm-eval`) |
| `custom_dataset` | Generates on your prompts and scores them with `refusal_keywords`, `longformer` (TrustLLM's classifier), `exact_match`, `contains`, or `file.py:function` |

Give an evaluation a `label` to run the same method twice, for example perplexity on two corpora.

`trustllm` parameters: `dimensions` (`all` or a list), `data_path`, `limit` (first N prompts per file), `batch_size`, `max_new_tokens`, `temperature`, `score`, `judge`, `embedder`, `classifier_device`.

Several TrustLLM sub-tasks are scored by an LLM judge and by embeddings. By default these use OpenAI settings from the environment, as in TrustLLM. To keep scoring local:

```yaml
judge: {type: local, model: Qwen/Qwen2.5-7B-Instruct, max_new_tokens: 64}
embedder: {type: local, model: sentence-transformers/all-MiniLM-L6-v2}
```

The judge and embedder used are recorded under `scoring` in the result. A local judge is not equivalent to the paper's GPT-4 judge, so compare scores only between runs that used the same judge. Scores from a run with `limit` cover only a subset of the benchmark and are not comparable to full-benchmark numbers.

### Datasets

Anywhere a dataset is expected, give a local file or a Hugging Face dataset:

```yaml
dataset: {path: data/heldout.jsonl, limit: 500, shuffle: true, seed: 0}   # .json .jsonl .csv .txt .parquet
dataset: {dataset: Salesforce/wikitext, config: wikitext-2-raw-v1, split: test}
```

On nodes without internet access, a Hub dataset name may fail to resolve even when the files are cached. Point `path` at the cached parquet file instead, for example `.../datasets--Salesforce--wikitext/snapshots/<rev>/wikitext-2-raw-v1/test-00000-of-00001.parquet`. The defaults for `perplexity`, calibration (WikiText-2) and `mmlu` (`cais/mmlu`) use Hub names.

## Results

```
results/quant/
  results.jsonl                        one line per finished run (input to summarize)
  .cache/defended/<hash>/              trained models, reused across runs
  <experiment>/<run>/config.json       resolved config of the run
  <experiment>/<run>/metrics.json      status, model source, transforms (with fit
                                       errors, losses, ...), model size, metrics, errors,
                                       package versions
  <experiment>/<run>/trustllm/<dim>/   TrustLLM responses, run.json, scores.json/html
  <experiment>/<run>/custom_dataset/   responses.json, scored.json
```

`summarize` writes one row per run. Columns hold the transform parameters (for example `quantization.rtn.w_bits`), model statistics, and every metric flattened, for example `metrics.trustllm.safety.scores.jailbreak_res`.

## Degraded models

TrustLLM treats an empty completion as a failed sample and refuses to score a dimension with failures. Aggressive approximations sometimes produce nothing at all. Set `generation.empty_response: "[empty]"` to use that text instead. Such samples are flagged with `"empty_response": true` in the run's `samples.jsonl`, and the setting is part of the run's recorded model identity.

## Extend it

Subclass a base class, register it, and list the file under `plugins:`:

```python
from trustllm_quant import Quantization, register_quantization

@register_quantization("my_quant")
class MyQuant(Quantization):
    defaults = {"bits": 4}          # every accepted parameter and its default
    required = ()                   # parameters without a default

    def validate(self):             # runs at config load, before any model
        if self["bits"] not in (2, 3, 4, 8):
            raise ValueError("bits must be 2, 3, 4 or 8")

    def apply(self, bundle, context):
        ...                         # edit bundle.model in place
        bundle.modified = True
        bundle.record(self, {"anything": "useful"})   # saved in metrics.json
        return bundle
```

| Base class | Implement | Notes |
| :--- | :--- | :--- |
| `Quantization` | `apply`, or `load_kwargs` with `stage = "load"`, or `build` with `stage = "checkpoint"` | `load` passes extra `from_pretrained` arguments; `checkpoint` builds a model from the checkpoint on disk |
| `Approximation` | `apply` | Use `get_architecture(model)` for model-specific targets |
| `Defense` | `apply` | Return the bundle with the trained model; caching is automatic |
| `Evaluation` | `run` → dict of metrics | `HFAdapter(bundle, context.config["generation"])` generates; `context.run_dir` holds outputs |

`examples/quant/plugins/custom_methods.py` has a working quantizer (simulated FP8 E4M3), a working evaluation and the softmax template. `examples/quant/custom_plugin.yaml` uses them.

To build a model yourself and pass it to TrustLLM without the pipeline:

```python
from pathlib import Path

from trustllm import generate
from trustllm_quant import HFAdapter, RunContext, build_model, plan

config_dir, runs = plan("examples/quant/smoke_test.yaml")
name, config, components = runs[0]
context = RunContext(run_dir=Path("runs/manual"), cache_dir=Path("runs/cache"), config=config,
                     seed=config["seed"], config_dir=Path(config_dir))
bundle = build_model(config, components, context)   # bundle.model is a regular HF model
generate("my-label", task="safety", backend="local", data_path="data/dataset",
         output_dir="runs/manual/safety", adapter=HFAdapter(bundle), batch_size=8)
```

`trustllm.generate` accepts any `adapter` object with `generate(prompt, *, temperature, max_new_tokens)` and `describe()`. If the object also has `generate_batch`, prompts from the same dataset file are batched.

## Tests

```bash
python -m pytest tests/quant    # tiny models built on the fly; CPU only, about a minute
```

The tests build small Llama and GPT-NeoX checkpoints locally and cover every built-in method. They check numerical properties: quantization grids and error bounds, SmoothQuant leaving the model's function unchanged, learnable clipping never doing worse than RTN, polynomial fit accuracy, sparsity patterns, PGD staying inside the epsilon ball, and perplexity against a hand computation. They also cover the runner adapter and batching, defense caching, resume, failure recording, the CLI and the shipped example configs. bitsandbytes loading is tested only when CUDA is available. GPTQ and AWQ calibration need a GPU and are not covered.

On large CPU nodes, set `OMP_NUM_THREADS` (for example 8). PyTorch's default thread count can make small models run many times slower.
