# Faseeh - The Open-Source Arabic LLM Family

<div align="center">

![Faseeh Logo](https://img.shields.io/badge/Faseeh-Arabic%20LLM%20Family-00A862?style=for-the-badge&logo=huggingface)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat&logo=pytorch)](https://pytorch.org/)
[![DeepSpeed](https://img.shields.io/badge/DeepSpeed-ZeRO--3-FF6600?style=flat)](https://www.deepspeed.ai/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E)](https://huggingface.co/faseeh)

**Open-weight, transparently trained Large Language Models for Arabic dialects**

[Documentation](#documentation) · [Quick Start](#quick-start) · [Models](#models) · [Corpus](#corpus) · [Contributing](#contributing) · [Research](#research)

</div>

---

## Overview

Faseeh (فصيح, meaning "eloquent" in Arabic) is a complete, transparent LLM pipeline for Arabic language models. Unlike existing Arabic LLMs that are partially closed or insufficiently dialect-aware, Faseeh provides:

- **Full transparency**: Auditable training data, complete training logs, carbon tracking, and data provenance records
- **Dialect coverage**: Khaleeji (Gulf), Shami (Levant), Masri (Egypt), Maghrebi (North Africa), and Modern Standard Arabic (MSA)
- **Open weights**: All model checkpoints and weights released under Apache-2.0
- **Community-trained**: Built with contributions from NLP researchers, data annotators, and developers across the Arab world

## Problem Statement

Existing Arabic LLMs face critical limitations:

| Model | Status | Dialect Coverage | Training Data Transparency |
|-------|--------|------------------|---------------------------|
| JAIS (UAE TII) | Partially open | Limited | Not fully auditable |
| NLLB (Meta) | Open | All dialects (shallow) | Partial |
| AceGPT | Open | MSA primary | Limited |
| Fanar | Closed | Limited | Not available |

**The Gap**: No open-weight Arabic LLM family with deep dialect understanding, fully auditable training data, and community governance.

## Models

### Faseeh-Base (7B)

Decoder-only transformer trained from scratch on 200B+ Arabic tokens.

| Parameter | Value |
|-----------|-------|
| Parameters | 7.1B |
| Layers | 32 |
| Attention Heads | 32 |
| Hidden Size | 4096 |
| Vocab Size | 65,536 |
| Max Sequence Length | 4,096 |
| Training Tokens | 200B+ |

### Faseeh-Chat

Instruction-tuned version with RLHF using Arabic cultural values:
- Respect for elders (احترام الكبار)
- Modesty (التواضع)
- Hospitality norms (كرم الضيافة)
- Regional politeness conventions

Built by regional human preference annotators across 12 Arab countries.

### Faseeh-Judge

Evaluation harness with 50+ Arabic NLP benchmarks:
- **Fara'id Math**: Islamic inheritance calculation problems
- **Wasmiyya Star Names**: Traditional Arabic astronomical terminology
- **Gulf Proverbs**: Cultural proverb understanding and generation
- **Dialect Classification**: Khaleeji/Shami/Masri/Maghrebi/MSA identification
- **Sentiment Analysis**: Dialect-aware sentiment across domains
- **NER**: Arabic named entity recognition with dialect tags
- **Machine Translation**: Arabic-English, Arabic-French bidirectional

## Corpus (Faseeh-Corpus)

Community-curated, deduplicated, ethically-sourced Arabic text corpus:

### Data Sources
- **Common Crawl**: Arabic subset (filtered, deduplicated)
- **OSCAR**: Open Arabic web corpus
- **Arabic Wikipedia**: Full dump with revision history
- **Tashkeela**: Diacritized Arabic text for morphological analysis
- **OPUS**: Parallel corpora with subtitle data
- **Regional Publishers**: Donated content with explicit licensing
- **Social Media**: Public posts with dialect labels (opt-in)

### Dialect Tagging
Every paragraph tagged with dialect classification:
- `msa` - Modern Standard Arabic
- `khaleeji` - Gulf Arabic (KSA, UAE, Kuwait, Qatar, Bahrain, Oman)
- `shami` - Levantine Arabic (Jordan, Lebanon, Syria, Palestine)
- `masri` - Egyptian Arabic
- `maghrebi` - North African (Morocco, Algeria, Tunisia, Libya)

## Tokenizer (Faseeh-Tokenizer)

SentencePiece tokenizer optimized for Arabic morphology:

- **Clitic handling**: Proclitics (بـ, كـ, لـ, فـ, وـ, الـ) properly segmented
- **Definite article**: الـ treated as separable morpheme
- **Dialectal suffixes**: Egyptian/Palestinian ـتش, Levantine ـلك, Gulf ـچ
- **Diacritics**: Optional diacritic preservation for MSA tasks
- **Byte-fallback**: Handles code-switching (Arabic-English, Arabizi)

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Faseeh Ecosystem                         │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────────────┐ │
│  │ Faseeh-     │  │ Faseeh-     │  │ Faseeh-Base/Chat     │ │
│  │ Corpus      │─▶│ Tokenizer   │─▶│ PyTorch + DeepSpeed  │ │
│  │ (200B+      │  │ (65K vocab) │  │ ZeRO-3 Training      │ │
│  │  tokens)    │  │             │  │                      │ │
│  └─────────────┘  └─────────────┘  └──────────────────────┘ │
│         │                                    │               │
│         ▼                                    ▼               │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────────────┐ │
│  │ Data        │  │ Hugging     │  │ Faseeh-Judge         │ │
│  │ Provenance  │  │ Face Hub    │  │ Evaluation Harness   │ │
│  │ & Ethics    │  │ Publishing  │  │ (50+ benchmarks)     │ │
│  └─────────────┘  └─────────────┘  └──────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU (A100 80GB recommended for training, RTX 3090+ for inference)
- 100GB+ storage for corpus, 50GB for model checkpoints
- CUDA 12.1+

### Installation

```bash
# Clone the repository
git clone https://github.com/Wsh7Ash/faseeh.git
cd faseeh

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate  # Windows

# Install dependencies
pip install -e ".[training,dev]"
```

### Inference

```python
from faseeh import FaseehModel, FaseehTokenizer

# Load model
tokenizer = FaseehTokenizer.from_pretrained("Wsh7Ash/faseeh-base-7b")
model = FaseehModel.from_pretrained("Wsh7Ash/faseeh-base-7b")

# Generate text
prompt = "ما هي عاصمة الأردن؟"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
# Output: عاصمة الأردن هي عمّان، وهي أكبر مدن المملكة...
```

### Corpus Building

```bash
# Download and process corpus
faseeh-corpus collect --sources commoncrawl,oscar,wikipedia --dialect-tag auto
faseeh-corpus deduplicate --method minhash --threshold 0.85
faseeh-corpus tag-dialects --model fasttext-ar-dialects

# Build tokenizer
faseeh-tokenize train --corpus ./data/corpus --vocab-size 65536 --output tokenizer/

# Verify corpus stats
faseeh-corpus stats --corpus ./data/corpus
```

### Training

```bash
# Single GPU (testing)
faseeh-train --config configs/training_base.yaml --gpus 1

# Multi-GPU with DeepSpeed ZeRO-3
deepspeed --num_gpus=8 src/faseeh/train/train.py \
  --deepspeed configs/deepspeed_zero3.json \
  --config configs/training_base.yaml

# With WANDB logging
WANDB_PROJECT=faseeh WANDB_ENTITY=your_org faseeh-train \
  --config configs/training_base.yaml \
  --log wandb
```

### Evaluation

```bash
# Run full evaluation suite
faseeh-eval --model Wsh7Ash/faseeh-base-7b --suite full

# Run specific benchmark
faseeh-eval --model Wsh7Ash/faseeh-chat-7b --benchmark arabic-mmlu

# Generate evaluation report
faseeh-eval --model Wsh7Ash/faseeh-chat-7b --report --output eval_report.md
```

### API Server

```bash
# Start inference API
faseeh-chat serve --model Wsh7Ash/faseeh-chat-7b --port 8000

# Test the API
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '"{\"messages\": [{\"role\": \"user\", \"content\": \"اكتب قصة قصيرة بالعربية\"}]}"'
```

## Training Details

### Hardware Requirements

| Scale | GPUs | VRAM | Training Time | Cost Estimate |
|-------|------|------|---------------|---------------|
| 1B params | 4x A100 80GB | 320GB | ~2 weeks | ~$15K |
| 7B params | 64x A100 80GB | 5TB | ~6 weeks | ~$500K |
| 70B params | 512x A100 80GB | 40TB | ~3 months | ~$4M |

### Carbon Tracking

All training runs tracked via [CodeCarbon](https://github.com/mlco2/codecarbon):

```json
{
  "training_run": "faseeh-base-7b-v1",
  "co2_emissions_kg": 2847.3,
  "energy_consumed_kwh": 4521.8,
  "region": "US-East",
  "renewable_energy_pct": 32.4
}
```

## Project Structure

```
faseeh/
├── src/faseeh/
│   ├── corpus/          # Corpus collection & processing
│   │   ├── collector.py     # Data source ingestion
│   │   ├── deduplicator.py  # MinHash/SimHash deduplication
│   │   └── dialect_tagger.py # Dialect classification
│   ├── tokenizer/       # Arabic-optimized tokenizer
│   │   ├── arabic_tokenizer.py # Morphology-aware tokenizer
│   │   └── trainer.py        # SentencePiece training
│   ├── model/           # Model architecture
│   │   ├── configuration_faseeh.py # Model config
│   │   ├── modeling_faseeh.py      # Transformer implementation
│   │   └── attention.py            # Flash attention
│   ├── train/           # Training pipeline
│   │   ├── trainer.py         # DeepSpeed training loop
│   │   ├── data_loader.py     # Streaming data pipeline
│   │   └── callbacks.py       # Logging & checkpointing
│   ├── chat/            # Inference & chat
│   │   ├── inference.py       # Text generation
│   │   ├── rlhf.py            # RLHF pipeline
│   │   └── serve.py           # FastAPI server
│   ├── evaluate/        # Evaluation harness
│   │   ├── judge.py           # Main evaluator
│   │   ├── benchmarks.py      # Benchmark suite
│   │   └── cultural_tests.py  # Cultural knowledge tests
│   ├── data/            # Data utilities
│   │   ├── hf_datasets.py     # HuggingFace Dataset integration
│   │   └── provenance.py      # Data provenance tracking
│   └── api/             # REST API
│       └── server.py          # Inference API endpoints
├── configs/             # Training & model configs
├── notebooks/           # Jupyter notebooks
├── rfcs/                # Request for Comments
├── scripts/             # Utility scripts
├── data/                # Local data directory
└── tests/               # Test suite
```

## Contributing

We welcome contributions from:

- **NLP Researchers**: Model architecture improvements, benchmark creation
- **Data Annotators**: Dialect labeling, cultural preference annotation
- **ML Engineers**: Training optimization, distributed systems
- **Linguists**: Arabic morphology expertise, dialect documentation
- **Ethicists**: Bias detection, cultural sensitivity review

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

### Working Groups

- **Corpus**: Data collection, cleaning, dialect tagging
- **Tokenizer**: Morphology-aware tokenization
- **Base Model**: Architecture, pre-training
- **Chat/RLHF**: Instruction tuning, cultural alignment
- **Evaluation**: Benchmarks, cultural tests
- **Infrastructure**: Distributed training, carbon tracking

## Academic Partnerships

This project is designed for academic collaboration:

- Co-authored papers on Arabic NLP benchmarks
- Research supervision for PhD students
- Shared compute resources for training experiments
- Open dataset releases with academic licenses

### Potential Research Topics

1. Arabic dialect code-switching in LLM outputs
2. Cultural value alignment in RLHF for Arabic speakers
3. Morphologically-aware tokenization efficiency
4. Low-resource dialect transfer learning
5. Bias detection in Arabic LLM training data

## Governance

See [GOVERNANCE.md](GOVERNANCE.md) for decision-making processes.

**Technical Steering Committee**: Elected from top contributors (code, data, research)

**RFC Process**: Major design decisions go through public RFCs in `/rfcs`

## License

- **Code**: Apache License 2.0
- **Model Weights**: Apache License 2.0
- **Corpus**: Mixed licenses (per-source, documented in provenance records)
- **Evaluation Data**: CC-BY-4.0

## Acknowledgments

- **Compute Partners**: SDAIA (KSA), QCRI (Qatar), TII (UAE), MBZUAI
- **Academic Partners**: NYU Abu Dhabi, Carnegie Mellon Qatar, KFUPM, JUST
- **Data Contributors**: Arabic Wikipedia, OSCAR, Common Crawl, regional publishers
- **Community**: All data annotators, researchers, and developers

## Contact

- **GitHub**: https://github.com/Wsh7Ash/faseeh
- **Hugging Face**: https://huggingface.co/Wsh7Ash/faseeh
- **Discord**: [Join our Discord](https://discord.gg/faseeh)
- **Email**: faseeh@example.com
- **Paper**: [Coming Soon - ACL 2026 Submission]

## Target Dialects

| Dialect | Countries | Speakers | Corpus Coverage |
|---------|-----------|----------|-----------------|
| MSA | All | 300M+ (written) | Excellent |
| Khaleeji | KSA, UAE, KW, QA, BH, OM | 35M | Good (improving) |
| Shami | JO, LB, SY, PS | 40M | Good |
| Masri | EG | 100M | Excellent |
| Maghrebi | MA, DZ, TN, LY | 60M | Fair (needs work) |
