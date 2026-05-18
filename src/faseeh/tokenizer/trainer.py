"""
Tokenizer Trainer
Handles training of the Arabic-optimized SentencePiece tokenizer.
"""

import os
import json
import tempfile
from pathlib import Path
from typing import List, Optional, Union
import shutil

from .arabic_tokenizer import FaseehTokenizer


def train_tokenizer(
    corpus_path: Union[str, Path],
    model_dir: Union[str, Path],
    vocab_size: int = 65536,
    model_type: str = 'bpe',
    character_coverage: float = 0.9995,
    max_sentence_length: int = 4192,
    seed_sentencepiece_size: int = 1000000,
) -> FaseehTokenizer:
    """
    Train a new FaseehTokenizer on Arabic corpus data.
    
    Args:
        corpus_path: Path to JSONL or text corpus file
        model_dir: Directory to save tokenizer model and vocab
        vocab_size: Target vocabulary size
        model_type: SentencePiece model type
        character_coverage: Character coverage ratio
        max_sentence_length: Maximum sentence length for training
        seed_sentencepiece_size: Number of sentences for training seed
        
    Returns:
        Trained FaseehTokenizer instance
    """
    corpus_path = Path(corpus_path)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract text from corpus if needed
    if corpus_path.suffix == '.jsonl':
        texts = []
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    doc = json.loads(line.strip())
                    text = doc.get('text', '')
                    if text:
                        texts.append(text)
                except json.JSONDecodeError:
                    continue
        
        # Write to temporary file for SentencePiece
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            for text in texts:
                f.write(text + '\n')
            input_file = f.name
    else:
        # Assume it's already a text file
        input_file = str(corpus_path)
    
    try:
        # Initialize trainer
        tokenizer = FaseehTokenizer()
        
        # Set model prefix
        model_prefix = str(model_dir / 'faseeh_tokenizer')
        
        # Train the tokenizer
        tokenizer.train(
            input_files=input_file,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            max_sentence_length=max_sentence_length,
            seed_sentencepiece_size=seed_sentencepiece_size,
        )
        
        return tokenizer
        
    finally:
        # Clean up temporary file if we created one
        if corpus_path.suffix == '.jsonl' and 'input_file' in locals():
            try:
                os.unlink(input_file)
            except OSError:
                pass


def train_from_directory(
    data_dir: Union[str, Path],
    model_dir: Union[str, Path],
    file_pattern: str = "*.jsonl",
    vocab_size: int = 65536,
    model_type: str = 'bpe',
    character_coverage: float = 0.9995,
    max_sentence_length: int = 4192,
    seed_sentencepiece_size: int = 1000000,
) -> FaseehTokenizer:
    """
    Train tokenizer from all matching files in a directory.
    
    Args:
        data_dir: Directory containing corpus files
        model_dir: Directory to save tokenizer model
        file_pattern: Glob pattern for files to include
        vocab_size: Target vocabulary size
        model_type: SentencePiece model type
        character_coverage: Character coverage ratio
        max_sentence_length: Maximum sentence length
        seed_sentencepiece_size: Number of sentences for training seed
        
    Returns:
        Trained FaseehTokenizer instance
    """
    data_dir = Path(data_dir)
    model_dir = Path(model_dir)
    
    # Find all matching files
    files = list(data_dir.glob(file_pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {file_pattern} found in {data_dir}")
    
    # Combine all files into a temporary file for training
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as outfile:
        for file_path in files:
            if file_path.suffix == '.jsonl':
                # Extract text from JSONL
                with open(file_path, 'r', encoding='utf-8') as infile:
                    for line in infile:
                        try:
                            doc = json.loads(line.strip())
                            text = doc.get('text', '')
                            if text:
                                outfile.write(text + '\n')
                        except json.JSONDecodeError:
                            continue
            else:
                # Copy text file directly
                with open(file_path, 'r', encoding='utf-8') as infile:
                    shutil.copyfileobj(infile, outfile)
    
    try:
        # Train tokenizer
        tokenizer = FaseehTokenizer()
        model_prefix = str(model_dir / 'faseeh_tokenizer')
        
        tokenizer.train(
            input_files=outfile.name,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            max_sentence_length=max_sentence_length,
            seed_sentencepiece_size=seed_sentencepiece_size,
        )
        
        return tokenizer
        
    finally:
        # Clean up temporary file
        try:
            os.unlink(outfile.name)
        except OSError:
            pass


def main():
    """CLI entry point for tokenizer training."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Faseeh Arabic tokenizer")
    parser.add_argument(
        "--corpus",
        required=True,
        help="Path to corpus file (JSONL or text) or directory"
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Directory to save tokenizer model"
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=65536,
        help="Target vocabulary size"
    )
    parser.add_argument(
        "--model-type",
        choices=['bpe', 'unigram', 'char', 'word'],
        default='bpe',
        help="SentencePiece model type"
    )
    parser.add_argument(
        "--character-coverage",
        type=float,
        default=0.9995,
        help="Character coverage ratio"
    )
    parser.add_argument(
        "--max-sentence-length",
        type=int,
        default=4192,
        help="Maximum sentence length for training"
    )
    parser.add_argument(
        "--seed-size",
        type=int,
        default=1000000,
        help="Number of sentences for training seed"
    )
    parser.add_argument(
("--is-dir", action="store_true", help="Treat corpus argument as directory")
    )
    
    args = parser.parse_args()
    
    if args.is_dir:
        tokenizer = train_from_directory(
            data_dir=args.corpus,
            model_dir=args.model_dir,
            vocab_size=args.vocab_size,
            model_type=args.model_type,
            character_coverage=args.character_coverage,
            max_sentence_length=args.max_sentence_length,
            seed_sentencepiece_size=args.seed_size,
        )
    else:
        tokenizer = train_tokenizer(
            corpus_path=args.corpus,
            model_dir=args.model_dir,
            vocab_size=args.vocab_size,
            model_type=args.model_type,
            character_coverage=args.character_coverage,
            max_sentence_length=args.max_sentence_length,
            seed_sentencepiece_size=args.seed_size,
        )
    
    print(f"Tokenizer trained successfully!")
    print(f"  Model saved to: {args.model_dir}/")
    print(f"  Vocabulary size: {tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    main()
