# Contributing to Faseeh

Thank you for your interest in contributing to Faseeh! This project aims to build the most comprehensive open-source Arabic LLM family, and we need contributions from across the Arab world and beyond.

## Ways to Contribute

### 1. Data Contributions
- **Corpus Collection**: Help us find and license Arabic text datasets
- **Dialect Annotation**: Label text by dialect (Khaleeji, Shami, Masri, Maghrebi, MSA)
- **Cultural Review**: Identify bias, stereotypes, or cultural insensitivity in training data
- **Parallel Data**: Contribute Arabic-English/French parallel corpora

### 2. Model Development
- **Architecture**: Improve transformer architecture for Arabic morphology
- **Tokenizer**: Enhance clitic handling and dialectal suffixes
- **Training**: Optimize DeepSpeed configurations, reduce memory footprint
- **Evaluation**: Create new benchmarks, especially dialect-specific tests

### 3. Infrastructure
- **Distributed Training**: Improve multi-node training efficiency
- **Carbon Tracking**: Enhance emissions monitoring and reporting
- **Data Pipeline**: Optimize corpus processing speed and quality
- **API Server**: Improve inference latency and throughput

### 4. Documentation & Research
- **Documentation**: Improve guides, tutorials, and API docs
- **Research Papers**: Co-author papers on Arabic NLP
- **Notebooks**: Create educational Jupyter notebooks
- **Benchmarks**: Design culturally relevant evaluation tasks

## Getting Started

1. **Fork the repository** and clone locally
2. **Create a virtual environment** and install dependencies:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev,training]"
   ```
3. **Pick an issue** from our [issue tracker](https://github.com/Wsh7Ash/faseeh/issues) or propose a new one
4. **Create a branch** with descriptive name: `feature/dialect-tagging-improvement`
5. **Make your changes** following our coding standards
6. **Write tests** for any new functionality
7. **Submit a Pull Request** with clear description of changes

## Code Standards

- **Python**: Follow PEP 8, use type hints, max line length 100
- **Formatting**: Black + Ruff (run `make format` before committing)
- **Type Checking**: mypy must pass with zero errors
- **Testing**: pytest with minimum 80% coverage for new code
- **Documentation**: All public APIs must have docstrings

## Pull Request Process

1. Update documentation if your PR changes behavior
2. Add tests for new functionality
3. Ensure CI passes (linting, tests, type checking)
4. Request review from at least one maintainer
5. Address review comments promptly

## Commit Messages

We use [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `refactor:` Code refactoring
- `test:` Test additions or changes
- `chore:` Maintenance tasks

Example: `feat(tokenizer): add Egyptian suffix handling for -تش`

## Working Groups

Join the working group that matches your expertise:

| Group | Focus | Channel |
|-------|-------|---------|
| Corpus | Data collection & cleaning | #wg-corpus |
| Tokenizer | Morphology-aware tokenization | #wg-tokenizer |
| Base Model | Pre-training architecture | #wg-base-model |
| Chat/RLHF | Instruction tuning | #wg-chat |
| Evaluation | Benchmarks & tests | #wg-eval |
| Infrastructure | Distributed systems | #wg-infra |

## Code of Conduct

- Respect all contributors regardless of background or nationality
- Arabic dialect diversity is a feature, not a bug
- Cultural sensitivity is paramount
- Constructive feedback only

## Academic Contributions

Researchers: we offer co-authorship on papers resulting from significant contributions. Contact us at faseeh@example.com to discuss research partnerships.

## Data Contributor Agreement

When contributing data, you confirm:
- You have the right to share this data
- You understand it will be used under the specified license
- Personal data has been properly anonymized
- You consent to attribution in our corpus documentation
