"""Tests for Faseeh components."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))


def test_imports():
    """Test that all modules can be imported."""
    from faseeh import FaseehConfig, FaseehForCausalLM, FaseehTokenizer
    from faseeh.corpus import ArabicCorpusCollector, ArabicDeduplicator, ArabicDialectTagger
    from faseeh.data import ArabicDataset, DataProvenanceTracker
    assert FaseehConfig is not None
    print("All imports successful!")


def test_config():
    """Test model configuration."""
    from faseeh import FaseehConfig
    config = FaseehConfig(vocab_size=65536, hidden_size=4096)
    assert config.vocab_size == 65536
    assert config.hidden_size == 4096
    assert config.num_hidden_layers == 32
    assert config.num_attention_heads == 32
    print(f"Config test passed!")


def test_tokenizer():
    """Test tokenizer initialization."""
    from faseeh import FaseehTokenizer
    tokenizer = FaseehTokenizer()
    assert tokenizer is not None
    assert tokenizer.vocab_size == 65536
    print(f"Tokenizer test passed!")


def test_provenance():
    """Test data provenance tracker."""
    from faseeh.data import DataProvenanceTracker
    tracker = DataProvenanceTracker(enabled=True)
    tracker.add_source("test.jsonl", "apache-2.0", "train", 100)
    tracker.add_source("eval.jsonl", "cc-by-4.0", "eval", 50)
    info = tracker.get_info()
    assert info["num_sources"] == 2
    print(f"Provenance test passed!")


def test_corpus_pipeline():
    """Test corpus pipeline components."""
    from faseeh.corpus import ArabicCorpusCollector, ArabicDeduplicator, ArabicDialectTagger
    collector = ArabicCorpusCollector()
    assert collector is not None
    deduplicator = ArabicDeduplicator(threshold=0.85)
    assert deduplicator.threshold == 0.85
    tagger = ArabicDialectTagger()
    assert tagger is not None
    dialect, confidence = tagger.tag_text("مرحبا بك")
    assert dialect in ['msa', 'khaleeji', 'shami', 'masri', 'maghrebi']
    print(f"Corpus pipeline test passed!")


if __name__ == "__main__":
    test_imports()
    test_config()
    test_tokenizer()
    test_provenance()
    test_corpus_pipeline()
    print("\nAll tests passed!")
