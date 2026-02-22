# Engram on NanoGPT

An implementation of the **Engram** memory mechanism from DeepSeek's paper on top of a NanoGPT-style GPT-2 architecture, trained from scratch on WikiText-103.

## What is Engram?

Engram augments a transformer language model with an explicit n-gram memory layer. Instead of relying solely on attention to capture local token patterns, it maintains hash-indexed embedding tables for different n-gram orders (bigrams, trigrams, etc.). At a chosen transformer layer, the Engram output is injected into the hidden states via a gated residual, giving the model a fast, direct lookup path for surface-level token co-occurrence patterns alongside the standard attention mechanism.

## Architecture

### Engram Layer (`engram.py`)

The `EngramLayer` operates in three stages:

1. **N-gram retrieval** — For each token position, a sliding window extracts context of size `n` for each configured n-gram order. Each window is hashed using a fixed random weight vector and mapped to an index into a learned embedding table. Multiple hash heads per order reduce collision effects. All retrieved vectors are concatenated to form the raw memory tensor.

2. **Gated projection** — The memory tensor is projected to model dimension for both a gate key and a value. The gate score is computed as a dot product between the (RMSNorm'd) hidden state query and the memory key, passed through sigmoid. The value is scaled by this gate, giving the model control over how much n-gram information to integrate at each position.

3. **Depthwise causal convolution** — The gated value passes through a zero-initialized depthwise `Conv1d` (kernel size 4). Zero initialization means the Engram contribution starts at zero and grows gradually during training, preventing disruption to the base model's learning signal early on. A SiLU residual is added back for the final output.

**Config defaults:**
| Parameter | Value | Description |
|---|---|---|
| `ngram_orders` | `[2, 3]` | Bigram + trigram |
| `num_heads` | `2` | Hash heads per order |
| `bucket_size` | `100,000` | Hash table size |
| `engram_dim` | `192` | Total Engram embedding dim |
| `injection_layer` | `1` | Transformer layer index for injection |
| `d_model` | `384` | Model hidden dimension |

### Vocabulary Compression (`compression.py`)

`VocabCompressor` builds a canonical token mapping before training. Every token in the GPT-2 vocabulary is decoded, NFKC-normalized, lowercased, and stripped, then assigned a canonical ID. Tokens that differ only by casing or Unicode form (e.g., `"Apple"` and `" apple"`) are mapped to the same canonical ID. This reduces hash collisions in the n-gram tables and makes n-gram lookups more meaningful.

### GPT2WithEngram (`model.py`)

`GPT2WithEngram` wraps a standard GPT-2 (`AutoModelForCausalLM`) and injects the Engram layer using a **forward hook** registered on the target transformer block. On each forward pass, the hook intercepts the block's output hidden state, runs it through `EngramLayer` alongside the original `input_ids`, and adds the result back as a residual before continuing through the remaining transformer layers.

The model is registered with HuggingFace's `AutoModelForCausalLM` and `AutoConfig` systems for full compatibility with the `transformers` ecosystem (saving, loading, Hub push).

**NanoGPT config used for training:**
| Parameter | Value |
|---|---|
| `n_embd` | 384 |
| `n_layer` | 6 |
| `n_head` | 6 |
| `resid_pdrop` | 0.1 |
| `embd_pdrop` | 0.1 |
| `attn_pdrop` | 0.1 |

## Training (`train.py`)

**Dataset:** WikiText-103-raw-v1, tokenized with the GPT-2 tokenizer, context length 128.

**Training setup:**
- Batch size: 128
- Epochs: 10
- Validation every 500 steps + end of each epoch
- Gradient clipping: norm 1.0
- bfloat16 mixed precision (`torch.autocast` + model parameters cast at init)
- `torch.compile()` applied to both the GPT-2 backbone and the Engram layer separately

**Optimizer:** Fused AdamW with separate parameter groups:
- GPT-2 parameters: lr `1e-3`, weight decay `0.01`
- Engram parameters: lr `5e-3`, no weight decay

**Scheduler:** Linear warmup over 100 steps, then linear decay to 0.

**Logging:** Weights & Biases — train loss per step, validation loss and perplexity every 500 steps and per epoch.

### Running training

```bash
python train.py
# With Hub push after training:
python train.py --push-to-hub --repo-id your-username/your-repo
# Without W&B:
python train.py --no-wandb
```

### Running on Modal (cloud GPU)

`modal_run.py` sets up a Modal A100 environment with all dependencies and exposes two entry points:

```bash
# Train on Modal
modal run modal_run.py::train

# Run inference on Modal
modal run modal_run.py::inference
```

## Inference (`inference.py`)

Loads the trained model from the HuggingFace Hub and generates text with sampling (temperature 0.7, top-k 50).

```bash
python inference.py
```

## Project Structure

```
engram/
├── config.py         # EngramConfig (HuggingFace PretrainedConfig)
├── compression.py    # VocabCompressor — canonical token mapping
├── engram.py         # EngramLayer — n-gram retrieval, gating, conv
├── model.py          # GPT2WithEngram — hook-based Engram injection
├── train.py          # Training loop (WikiText-103, W&B, Hub push)
├── inference.py      # Text generation from Hub checkpoint
├── modal_run.py      # Modal cloud training/inference orchestration
└── engram_paper.pdf  # Reference paper
```

## Dependencies

```
python >= 3.12
torch >= 2.10.0
transformers >= 4.57.6
datasets >= 4.5.0
wandb >= 0.24.0
modal >= 1.3.1
tqdm >= 4.67.1
```

Install with:

```bash
pip install -e .
```
