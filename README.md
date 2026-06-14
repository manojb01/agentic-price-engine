# Deal Hunter

An end-to-end agentic ML system built around **8 specialized AI agents** for autonomous deal detection and product price estimation. An **Autonomous Planner** (GPT-5.1 tool-calling loop) orchestrates the pipeline — deciding when to scan feeds, when to price items, and when to alert — while a three-model ensemble estimator (retrieval-augmented LLM + fine-tuned Llama + deep residual network) predicts the fair market value of any consumer product from its text description. When a product is priced significantly below its estimated market value, the system pushes a real-time notification automatically.

**Key result:** The ensemble achieves **$29.90 MAE** on a 10,000-item held-out test set — outperforming GPT-5.1 zero-shot ($44.74), Claude 4.5 Sonnet ($47.10), and every other individual model evaluated.

**Stack:** Python · OpenAI GPT-5.1 · Llama 3.2 · PyTorch · ChromaDB · Modal · Groq · HuggingFace · Weights & Biases · Gradio · Pushover

---

## Problem Statement

Consumers and resellers have no reliable, fast way to assess whether a listed price reflects fair market value. Discount aggregators surface deals but don't tell you what the item is actually worth. This project builds a data-driven pricing engine trained on **820,000 real Amazon product listings** across 8 categories and wraps it in an autonomous agent that monitors live RSS deal feeds, estimates prices in real time, and pushes notifications when the discount exceeds a configurable threshold.

---

## Architecture

![Deal Hunter Architecture](architecture.png)

### Agent Roster

| # | Agent | Class | Role |
|---|---|---|---|
| 1 | **Scanner** | `Scanner` | Parses live RSS deal feeds; uses structured LLM output to extract product title, price, and URL |
| 2 | **Planner** | `Planner` | Fixed-workflow orchestrator — scans feeds, prices each deal, sorts by discount, alerts on the best |
| 3 | **Autonomous Planner** | `AutonomousPlanner` | GPT-5.1 tool-calling loop — autonomously decides when to scan, estimate, and notify using three bound tools |
| 4 | **Retrieval Estimator** | `RetrievalEstimator` | RAG estimator: embeds description, retrieves 5 nearest neighbors from ChromaDB, sends context to GPT-5.1 |
| 5 | **Fine-Tuned Estimator** | `FineTunedEstimator` | Llama-3.2-3B with QLoRA adapters (r=256) fine-tuned on 800k listings, served on Modal GPU |
| 6 | **Neural Network Estimator** | `NeuralNetworkEstimator` | 10-layer PyTorch residual network on hashed BoW features — runs locally, zero API cost |
| 7 | **Ensemble Estimator** | `EnsembleEstimator` | Combines agents 4–6 with learned weights (80/10/10); degrades gracefully if any sub-estimator is unavailable |
| 8 | **Notifier** | `Notifier` | Sends Pushover push notifications with deal title, price, estimated value, and discount |

### Retrieval estimator (80%)

Encodes the product description with `sentence-transformers/all-MiniLM-L6-v2` (384-dim), retrieves the 5 nearest neighbors from a ChromaDB vector store of 20,000 catalog items, and sends the description plus retrieved context to GPT-5.1 for a price estimate. RAG grounds the LLM in actual market prices rather than parametric knowledge alone.

### Fine-tuned estimator (10%)

Llama-3.2-3B fine-tuned with QLoRA (4-bit NF4 quantization, LoRA adapters at r=32) on 800,000 product description→price pairs. Served serverlessly on Modal (T4 GPU, 4-bit quantization at inference). Learns domain-specific pricing distributions directly from training data.

### Deep residual network (10%)

A 10-layer PyTorch network with 4,096-dimensional hidden layers, LayerNorm, skip connections, and cosine annealing LR schedule. Trained on hashed bag-of-words features (5,000 dimensions via `HashingVectorizer`) with log-normalized targets and L1Loss. Runs entirely locally — no API cost at inference time.

The ensemble degrades gracefully: if Modal is unreachable or the weights file is missing, that estimator is dropped and the remaining weights are renormalized automatically.

---

## Data Pipeline

**Source:** [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)

**Categories:** Appliances, Automotive, Cell Phones & Accessories, Electronics, Musical Instruments, Office Products, Tools & Home Improvement, Toys & Games

| Stage | Detail |
|---|---|
| Raw ingestion | Stream product metadata from HuggingFace dataset |
| Filtering | Price range \$0.50–\$999.49; minimum description length 600 characters |
| Deduplication | Exact-match deduplication on title and full text |
| Price-weighted sampling | Quadratic price weights correct for heavy concentration of low-price items; Automotive ×0.05, Tools ×0.5 balance category skew. Final sample: **820,000 items** |
| Train/val/test split | 800k / 10k / 10k |
| LLM summarization | Each listing compressed to a 5-field structured summary (Title, Category, Brand, Description, Details) via `openai/gpt-oss-20b` on Groq Batch API — 1,000-item batches, low reasoning effort |
| Vector store | 800k training summaries embedded and indexed in ChromaDB |
| HuggingFace Hub | Published as `manojreddybethi/items_raw_full`, `manojreddybethi/items_full`, `manojreddybethi/items_prompts_full` |

---

## Model Benchmarks

All models evaluated on the same 10,000-item held-out test set. Metric: **Mean Absolute Error (MAE) in USD**.

| Model | MAE |
|---|---|
| Linear Regression (weight + text length features) | \$101.56 |
| NLP + Linear Regression (CountVectorizer, 2k features) | \$76.81 |
| Random Forest (100 trees, BoW features) | \$72.28 |
| GPT-4.1 Nano Fine-tuned | \$75.91 |
| XGBoost (1,000 estimators, lr=0.1) | \$68.23 |
| Llama-3.2-3B Fine-tuned Lite (QLoRA r=32, 1 epoch) | \$65.40 |
| Vanilla Neural Network (8-layer, PyTorch, BoW) | \$58.62 |
| GPT-4.1 Nano (zero-shot) | \$62.51 |
| Grok 4.1 Fast (zero-shot) | \$57.62 |
| Gemini 3 Pro (zero-shot) | \$50.54 |
| Claude 4.5 Sonnet (zero-shot) | \$47.10 |
| **Deep Residual Network (10-layer, skip connections, 800k items)** | **\$46.49** |
| GPT-5.1 (zero-shot, high reasoning) | \$44.74 |
| **Llama-3.2-3B Fine-tuned Full (QLoRA r=256, 3 epochs)** | **\$39.85** |
| GPT-5.1 RAG | \$30.19 |
| **Ensemble (Retrieval RAG + Fine-tuned Full + Deep ResNet)** | **\$29.90** |

**Key observations:**

- The final ensemble (\$29.90 MAE) outperforms every individual model including GPT-5.1 zero-shot (\$44.74) and comes within \$0.29 of GPT-5.1 RAG (\$30.19) — at a fraction of the API cost per query.
- The full fine-tuned Llama-3.2-3B (\$39.85) beats GPT-5.1 zero-shot after domain-specific QLoRA training on 800k examples at r=256. Scaling LoRA rank and training longer matters significantly: lite (\$65.40) vs full (\$39.85) is a \$25.55 MAE gap.
- The custom deep residual network (\$46.49) matches Claude 4.5 Sonnet zero-shot while running entirely locally at zero API cost per inference.
- Ensemble weights (retrieval-heavy by default) favor the RAG estimator because it anchors estimates in real catalog prices from the vector store.

---

## Fine-Tuning Details

| Setting | Value |
|---|---|
| Base model | `meta-llama/Llama-3.2-3B` |
| Method | QLoRA — 4-bit NF4 quantization + LoRA adapters |
| LoRA rank — lite | r=32, attention layers only (`q_proj`, `v_proj`, `k_proj`, `o_proj`), 1 epoch → \$65.40 MAE |
| LoRA rank — full | r=256, attention + MLP layers, 3 epochs → \$39.85 MAE |
| Optimizer | Paged AdamW 32-bit, lr=1e-4, cosine LR schedule, weight decay=0.001 |
| Batch size | 256 (full run on A100) |
| Training data | 800k product description → price prompt-completion pairs |
| Experiment tracking | Weights & Biases; checkpoints pushed to HuggingFace Hub |
| Serving | Modal T4 GPU, 4-bit quantization at inference, ~2s cold start |

---

## Project Layout

```
pricer/
  catalog/         Data pipeline: parsing, curation, LLM summarization, batch processing
  pricing/         Estimators: retrieval (RAG), fine-tuned (Modal), neural network, ensemble
  vectorstore/     ChromaDB client (thread-safe singleton) and build script
  evaluation/      Benchmarking and visualization utilities
  deals/           8 agents: Scanner, Planning Agent (tool-calling), Notifier, persistent deal memory
  serving/         Modal deployment for the fine-tuned Llama model
  config.py        Central configuration — all values overridable via environment variables
  cli.py           Command-line interface
  logging_setup.py Colored per-component logging + HTML formatter for the Gradio UI

notebooks/
  eda_and_results.ipynb   Dataset analysis and full model comparison chart
colab/
  finetune_llama.ipynb    QLoRA fine-tuning notebook (Google Colab T4/A100)

app.py             Gradio UI — deals table, live log stream, t-SNE vector plot
```

---

## Setup

```bash
pip install -e .
cp .env.example .env   # fill in API keys
```

**Required environment variables:**

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Retrieval estimator, scanner, planner |
| `PUSHOVER_USER` | Pushover notification user key |
| `PUSHOVER_TOKEN` | Pushover notification API token |
| `PRICER_NEURAL_NETWORK_WEIGHTS_PATH` | Absolute path to `deep_neural_network.pth` |

**Optional overrides:**

| Variable | Default | Purpose |
|---|---|---|
| `PRICER_VECTORSTORE_PATH` | `./products_vectorstore` | ChromaDB data directory |
| `PRICER_MODAL_APP_NAME` | `pricer-service` | Modal app name for the fine-tuned model |
| `PRICER_DEAL_THRESHOLD` | `50` | Minimum discount (\$) to trigger a notification |
| `PRICER_WEIGHT_RETRIEVAL` | `0.8` | Ensemble weight for the retrieval estimator |
| `PRICER_RETRIEVAL_MODEL` | `gpt-5.1` | Model used by the retrieval estimator |
| `PRICER_SCANNER_MODEL` | `gpt-5-mini` | Model used by the deal scanner |
| `PRICER_PLANNER_MODEL` | `gpt-5.1` | Model used by the agentic planner |

---

## CLI

```bash
# Estimate the fair market value of a product description
pricer price "Sony WH-1000XM5 wireless noise-cancelling headphones"

# Scan live deal feeds and print the top 5 opportunities
pricer scan [--test]

# Run one full scan → price → notify cycle
pricer hunt

# Build the product vector store from a HuggingFace dataset
pricer build-vectorstore manojreddybethi/items_full --split train

# Benchmark an estimator on a dataset split
pricer evaluate manojreddybethi/items_full --estimator ensemble --size 200

# Reset deal memory to the 2 most recent entries
pricer reset-memory
```

## Gradio UI

```bash
python app.py
```

Opens a browser UI with a live deals table, colored per-component log stream, and a 3D t-SNE scatter of the product embedding space. Runs the full pipeline on first page load, then automatically every 5 minutes. Only one pipeline run executes at a time — concurrent connections display existing state without triggering additional runs.

---

## Deploy the Fine-Tuned Model

```bash
modal deploy -m pricer.serving.modal_app
```

Deploys Llama-3.2-3B with LoRA adapters to Modal. The ensemble connects to it at inference time via `modal.Cls.from_name("pricer-service", "Pricer")`.
