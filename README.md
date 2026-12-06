# NLP Project II: Casual-to-Academic Paraphrasing and Metric Evaluation

A local LLM (via Ollama, no cloud APIs) rewrites casual English paragraphs in a formal academic style. The outputs are compared with human references using BLEU, METEOR, chrF and BERTScore.

## Repository layout

| Path | Content |
|---|---|
| `data_analysis.ipynb` | Dataset inspection, filtering and manual selection |
| `data/dev.jsonl`, `data/test.jsonl` | 20 development and 100 test pairs (`id`, `casual_text`, `formal_text`) |
| `metrics.py` | Corpus BLEU and chrF (`sacrebleu`), mean sentence METEOR (`NLTK`) |
| `experiment_log.py` | Saves every run (config, outputs, scores) and summarises runs |
| `evaluation.ipynb` | Prompt and model selection, temperature study, determinism, metric disagreements, few-shot, BERTScore |
| `a1_prompt_line.ipynb` | Effect of removing one prompt sentence (5 development samples) |
| `e2_batch.ipynb` | One-by-one vs single-prompt processing of 5 paragraphs |
| `g1_model_size.ipynb` | Qwen3 4B vs 8B comparison |
| `live_demo.ipynb` | Short live demo used in the video (14 + 10 model calls, nothing is saved) |
| `results/` | Saved runs and the temperature plot |

## Data

Source: Hugging Face dataset `Changyeli03/NLPFINALHF`, ACL casual–formal paragraph pairs, validation split. Pairs were filtered by length (30–100 words) and by regular expressions (URLs, LLM-style openers, maths symbols, table/figure references, markdown) and then selected manually. A few unwanted items remain in the data (e.g. plural "Tables" references and some Greek symbols).

## Setup

Tested on macOS (Apple M4, 24 GB RAM), Python 3.12.10, Ollama 0.40.17.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`metrics.py` downloads the NLTK resources `wordnet` and `punkt_tab` on first use.

### Models

| Ollama tag | ID | Quantization | Used in |
|---|---|---|---|
| `gemma3:4b` | `68ceab7e468a` | Q4_K_M | main model |
| `llama3.1:8b-instruct-q4_K_M` | `46e0c10c039e` | Q4_K_M | model selection |
| `qwen3:4b-q4_K_M` | `2bfd38a7daaf` | Q4_K_M | model-size comparison |
| `qwen3:8b` | `500a1f067a9f` | Q4_K_M | model-size comparison |

```bash
ollama pull gemma3:4b
ollama pull llama3.1:8b-instruct-q4_K_M
ollama pull qwen3:4b-q4_K_M
ollama pull qwen3:8b
```

### BERTScore model

BERTScore uses a local copy of `FacebookAI/roberta-large` (layer 17, no IDF, no baseline rescaling):

```bash
hf download FacebookAI/roberta-large config.json merges.txt model.safetensors \
  tokenizer.json tokenizer_config.json vocab.json --local-dir ~/roberta-large
```

## Generation parameters

| Parameter | Value |
|---|---|
| seed | 42 |
| num_ctx | 4096 |
| num_predict | 300 (1500 in `e2_batch.ipynb`) |
| top_p | 0.9 |
| top_k | 40 |
| repeat_penalty | 1.1 |
| temperature | 0.1, 0.7, 1.2 (test study); 0.1 elsewhere |
| think | False (Qwen3 comparison) |

The determinism experiment additionally uses seeds 1 and 2. The exact system prompt of each saved run is stored in its `config.json`.

## Running

Run the notebooks from the repository root, cell by cell in order. Cells that call a model create **new** timestamped folders in `results/`; existing results are not overwritten. Analysis cells load the most recent run with a given name.

## Main results (test set, 100 pairs, `gemma3:4b`)

| System | BLEU | METEOR | chrF | BERTScore |
|---|---|---|---|---|
| T = 0.1 | 20.45 | 47.01 | 53.67 | 92.58 |
| T = 0.7 | 20.02 | 46.80 | 53.48 | 92.57 |
| T = 1.2 | 20.01 | 46.42 | 53.35 | 92.47 |
| Copy of the input (baseline) | 24.62 | 55.40 | 54.54 | 93.40 |

Copying the input unchanged scores higher than the model on all four metrics, because the references stay close to the inputs. The scores therefore measure similarity to one reference rather than the quality of the style change.

## Video

YouTube (unlisted): _link to be added_
