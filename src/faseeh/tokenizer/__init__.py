"""
Faseeh Tokenizer
Arabic-optimized SentencePiece tokenizer handling morphology, clitics, and dialectal variations.
"""

import os
import json
import sentencepiece as spm
from pathlib import Path
from typing import List, Optional, Union, Dict, Any
import re

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class FaseehTokenizer:
    """Arabic-optimized tokenizer for Faseeh LLM family."""
    
    def __init__(
        self,
        vocab_file: Optional[str] = None,
        model_file: Optional[str] = None,
        tokenizer_model: Optional[str] = None,
    ):
        """
        Initialize the tokenizer.
        
        Args:
            vocab_file: Path to vocabulary file (JSON format)
            model_file: Path to SentencePiece model file
            tokenizer_model: Alternative to model_file
        """
        if model_file is None and tokenizer_model is not None:
            model_file = tokenizer_model
            
        self.sp_model = spm.SentencePieceProcessor()
        self.vocab_file = vocab_file
        self.model_file = model_file
        
        if model_file and Path(model_file).exists():
            self.load(model_file)
        else:
            # Initialize with default settings
            self._init_defaults()
        
        # Arabic-specific special tokens
        self.arabic_special_tokens = {
            '<arabic>': 0,      # Marks Arabic text segments
            '</arabic>': 1,     # End of Arabic segment
            '<arabiizi>': 2,    # Arabizi (Arabic written in Latin)
            '<code-switch>': 3, # Language switching marker
            '<dua>': 4,         # Islamic prayer/supplication
            '<hadith>': 5,      # Prophet Muhammad's sayings
            '<quran>': 6,       # Quranic text
            '<poetry>': 7,      # Arabic poetry
            '<proverb>': 8,     # Arabic proverb
            '<dialect:khaleeji>': 9,   # Gulf Arabic dialect tag
            '<dialect:shami>': 10,     # Levantine Arabic dialect tag
            '<dialect:masri>': 11,     # Egyptian Arabic dialect tag
            '<dialect:maghrebi>': 12,  # North African Arabic dialect tag
            '<dialect:msa>': 13,       # Modern Standard Arabic dialect tag
        }
        
        # Standard special tokens
        self.special_tokens = {
            '<pad>': 0,
            '<unk>': 1,
            '<bos>': 2,
            '<eos>': 3,
            '<mask>': 4,
        }
        
        # Merge all special tokens
        self.special_tokens.update(self.arabic_special_tokens)
        
        # Create reverse mapping
        self.id_to_token = {v: k for k, v in self.special_tokens.items()}
        self.id_to_token.update({i: f'<extra_id_{i}>' for i in range(100, 200)})
    
    def _init_defaults(self):
        """Initialize tokenizer with default settings."""
        # Set default vocab size and model type
        self.vocab_size = 65536
        self.model_type = 'bpe'  # or 'unigram', 'char', 'word'
        self.character_coverage = 0.9995
        self.user_defined_symbols = list(self.special_tokens.keys())
    
    def load(self, model_file: str):
        """Load a SentencePiece model from file."""
        if not Path(model_file).exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        self.sp_model.load(model_file)
        self.model_file = model_file
        self.vocab_size = self.sp_model.get_piece_size()
        
        # Update special tokens based on actual model
        self._update_special_tokens_from_model()
    
    def _update_special_tokens_from_model(self):
        """Update special tokens mapping based on loaded model."""
        # Reset to defaults first
        self.special_tokens = {
            '<pad>': 0,
            '<unk>': 1,
            '<bos>': 2,
            '<eos>': 3,
            '<mask>': 4,
        }
        self.special_tokens.update(self.arabic_special_tokens)
        
        # Check which special tokens actually exist in the model
        existing_tokens = set()
        for i in range(self.sp_model.get_piece_size()):
            piece = self.sp_model.id_to_piece(i)
            existing_tokens.add(piece)
        
        # Filter special tokens to only those that exist
        filtered_special = {}
        for token, default_id in self.special_tokens.items():
            if token in existing_tokens:
                # Find actual ID in model
                actual_id = self.sp_model.piece_to_id(token)
                filtered_special[token] = actual_id
            else:
                # Assign new ID (this would require retraining)
                # For now, skip or use default
                pass
        
        self.special_tokens = filtered_special
        self.id_to_token = {v: k for k, v in self.special_tokens.items()}
        
        # Add extra IDs for missing special tokens
        next_extra_id = 100
        for token in self.special_tokens.keys():
            if token not in self.id_to_token.values() and token not in ['<pad>', '<unk>', '<bos>', '<eos>', '<mask>']:
                # These are user-defined symbols that should exist
                pass
    
    def save(self, model_file: str, vocab_file: Optional[str] = None):
        """Save the tokenizer model and vocabulary."""
        if self.sp_model.get_piece_size() == 0:
            raise ValueError("Model not loaded or trained")
        
        self.sp_model.save(model_file)
        self.model_file = model_file
        
        if vocab_file:
            self.save_vocab(vocab_file)
            self.vocab_file = vocab_file
    
    def save_vocab(self, vocab_file: str):
        """Save vocabulary to JSON file."""
        vocab = {}
        for i in range(self.sp_model.get_piece_size()):
            piece = self.sp_model.id_to_piece(i)
            vocab[piece] = i
        
        # Add any missing special tokens
        for token, token_id in self.special_tokens.items():
            if token not in vocab:
                vocab[token] = token_id
        
        with open(vocab_file, 'w', encoding='utf-8') as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)
    
    def train(
        self,
        input_files: Union[str, List[str]],
        model_prefix: str,
        vocab_size: int = 65536,
        model_type: str = 'bpe',
        character_coverage: float = 0.9995,
        user_defined_symbols: Optional[List[str]] = None,
        max_sentence_length: int = 4192,
        seed_sentencepiece_size: int = 1000000,
        shuffle_input_sentence: bool = True,
    ):
        """
        Train a SentencePiece model on Arabic text.
        
        Args:
            input_files: Path(s) to input text file(s)
            model_prefix: Prefix for output model files
            vocab_size: Size of vocabulary
            model_type: Model type ('bpe', 'unigram', 'char', 'word')
            character_coverage: Amount of characters covered by model
            user_defined_symbols: List of user-defined symbols
            max_sentence_length: Maximum sentence length
            seed_sentencepiece_size: Number of sentences for training seed
            shuffle_input_sentence: Whether to shuffle sentences
        """
        if user_defined_symbols is None:
            user_defined_symbols = list(self.special_tokens.keys())
        
        # Ensure Arabic-specific symbols are included
        arabic_symbols = list(self.arabic_special_tokens.keys())
        for symbol in arabic_symbols:
            if symbol not in user_defined_symbols:
                user_defined_symbols.append(symbol)
        
        # Convert input to string if needed
        if isinstance(input_files, list):
            input_files = ','.join(input_files)
        
        # Train SentencePiece model
        spm.SentencePieceTrainer.train(
            input=input_files,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            user_defined_symbols=user_defined_symbols,
            max_sentence_length=max_sentence_length,
            seed_sentencepiece_size=seed_sentencepiece_size,
            shuffle_input_sentence=shuffle_input_sentence,
            # Arabic-specific normalization
            normalize_rule_name='identity',  # We'll do our own normalization
            remove_extra_whitespaces=False,  # Keep Arabic spacing
        )
        
        # Load the trained model
        model_file = f"{model_prefix}.model"
        self.load(model_file)
        
        # Save vocab if requested
        vocab_file = f"{model_prefix}.vocab.json"
        self.save_vocab(vocab_file)
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into subword units."""
        if not text:
            return []
        
        # Preprocess Arabic text
        processed_text = self._preprocess_arabic(text)
        
        # Tokenize with SentencePiece
        tokens = self.sp_model.encode(processed_text, out_type=str)
        
        return tokens
    
    def encode(
        self,
        text: Union[str, List[str]],
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: bool = False,
        return_tensors: Optional[str] = None,
    ) -> Union[List[int], List[List[int]], 'torch.Tensor']:
        """
        Encode text to token IDs.
        
        Args:
            text: Input text or list of texts
            add_special_tokens: Whether to add BOS/EOS tokens
            max_length: Maximum sequence length
            padding: Whether to pad to max_length
            return_tensors: Return as 'pt' for PyTorch tensors
            
        Returns:
            List of token IDs or PyTorch tensor
        """
        if isinstance(text, str):
            texts = [text]
            return_list = False
        else:
            texts = text
            return_list = True
        
        encoded = []
        for t in texts:
            # Preprocess
            processed = self._preprocess_arabic(t)
            
            # Encode with SentencePiece
            ids = self.sp_model.encode(processed, out_type=int)
            
            # Add special tokens
            if add_special_tokens:
                bos_id = self.special_tokens.get('<bos>', 2)
                eos_id = self.special_tokens.get('<eos>', 3)
                ids = [bos_id] + ids + [eos_id]
            
            # Truncate if needed
            if max_length and len(ids) > max_length:
                ids = ids[:max_length]
            
            # Pad if needed
            if padding and max_length:
                pad_id = self.special_tokens.get('<pad>', 0)
                while len(ids) < max_length:
                    ids.append(pad_id)
            
            encoded.append(ids)
        
        # Return format
        if return_list:
            result = encoded
        else:
            result = encoded[0]
        
        # Convert to tensor if requested
        if return_tensors == 'pt' and TORCH_AVAILABLE:
            import torch
            result = torch.tensor(result, dtype=torch.long)
        
        return result
    
    def decode(
        self,
        token_ids: Union[List[int], List[List[int]], 'torch.Tensor'],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = True,
    ) -> Union[str, List[str]]:
        """
        Decode token IDs back to text.
        
        Args:
            token_ids: Token ID(s) to decode
            skip_special_tokens: Whether to remove special tokens
            clean_up_tokenization_spaces: Whether to clean up spaces
            
        Returns:
            Decoded text string or list of strings
        """
        if TORCH_AVAILABLE and isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        
        if isinstance(token_ids[0], list):
            # Batch decoding
            return [self._decode_ids(ids, skip_special_tokens, clean_up_tokenization_spaces) 
                   for ids in token_ids]
        else:
            # Single sequence
            return self._decode_ids(token_ids, skip_special_tokens, clean_up_tokenization_spaces)
    
    def _decode_ids(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        """Decode a list of token IDs to string."""
        # Filter out special tokens if requested
        if skip_special_tokens:
            special_ids = set(self.special_tokens.values())
            token_ids = [id for id in token_ids if id not in special_ids]
        
        # Decode with SentencePiece
        text = self.sp_model.decode(token_ids)
        
        # Post-process Arabic text
        if clean_up_tokenization_spaces:
            text = self._postprocess_arabic(text)
        
        return text
    
    def _preprocess_arabic(self, text: str) -> str:
        """Preprocess Arabic text before tokenization."""
        if not text:
            return ""
        
        # Normalize various forms
        # Normalize Alef variants
        text = re.sub(r'[\u0622\u0623\u0625]', '\u0627', text)
        
        # Normalize Teh Marbuta
        text = re.sub(r'\u0629', '\u0647', text)
        
        # Normalize Yeh variants
        text = re.sub(r'[\u0649\u064A]', '\u064A', text)
        
        # Handle Kashida (tatweel) - remove or normalize
        text = re.sub(r'\u0640+', '', text)  # Remove tatweel
        
        # Normalize whitespace but preserve meaningful spacing
        text = re.sub(r'[\\s\\xa0]+', ' ', text)  # Replace whitespace with space
        text = text.strip()
        
        return text
    
    def _postprocess_arabic(self, text: str) -> str:
        """Postprocess Arabic text after decoding."""
        if not text:
            return ""
        
        # Fix spacing around punctuation
        # Arabic punctuation: ؟ ، ؛
        text = re.sub(r'\\s+([؟،؛])', r'\\1', text)  # Remove space before punctuation
        text = re.sub(r'([؟،؛])\\s+', r'\\1 ', text)  # Ensure space after punctuation
        
        # Fix spacing around Latin punctuation in Arabic context
        text = re.sub(r'\\s+([.,!?:;])', r'\\1', text)
        text = re.sub(r'([.,!?:;])\\s+', r'\\1 ', text)
        
        # Ensure proper spacing around parentheses and brackets
        text = re.sub(r'\\s+([\\(\\["{])', r'\\1', text)
        text = re.sub(r'([\\)\\]"])\\s+', r'\\1 ', text)
        
        # Remove extra spaces
        text = re.sub(r'\\s+', ' ', text)
        
        return text.strip()
    
    def get_vocab_size(self) -> int:
        """Get the vocabulary size."""
        return self.vocab_size
    
    def get_special_tokens(self) -> Dict[str, int]:
        """Get special tokens mapping."""
        return self.special_tokens.copy()
    
    def is_arabic(self, text: str) -> bool:
        """Check if text contains Arabic characters."""
        arabic_pattern = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]')
        return bool(arabic_pattern.search(text))
    
    def count_arabic_chars(self, text: str) -> int:
        """Count Arabic characters in text."""
        arabic_pattern = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]')
        return len(arabic_pattern.findall(text))


def main():
    """CLI entry point for tokenizer operations."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Faseeh Arabic tokenizer")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a new tokenizer')
    train_parser.add_argument('--input', required=True, nargs='+', help='Input text files')
    train_parser.add_argument('--model-prefix', required=True, help='Output model prefix')
    train_parser.add_argument('--vocab-size', type=int, default=65536, help='Vocabulary size')
    train_parser.add_argument('--model-type', choices=['bpe', 'unigram', 'char', 'word'], default='bpe')
    train_parser.add_argument('--character-coverage', type=float, default=0.9995)
    
    # Tokenize command
    tokenize_parser = subparsers.add_parser('tokenize', help='Tokenize text')
    tokenize_parser.add_argument('--model', required=True, help='Tokenizer model file')
    tokenize_parser.add_argument('--text', help='Text to tokenize')
    tokenize_parser.add_argument('--file', help='File containing text to tokenize')
    tokenize_parser.add_argument('--output', help='Output file for tokens')
    
    # Encode command
    encode_parser = subparsers.add_parser('encode', help='Encode text to IDs')
    encode_parser.add_argument('--model', required=True, help='Tokenizer model file')
    encode_parser.add_argument('--text', help='Text to encode')
    encode_parser.add_argument('--file', help='File containing text to encode')
    encode_parser.add_argument('--add-special-tokens', action='store_true', default=True)
    encode_parser.add_argument('--max-length', type=int, help='Maximum sequence length')
    
    # Decode command
    decode_parser = subparsers.add_parser('decode', help='Decode IDs to text')
    decode_parser.add_argument('--model', required=True, help='Tokenizer model file')
    decode_parser.add_argument('--ids', help='Comma-separated token IDs')
    decode_parser.add_argument('--file', help='File containing token IDs')
    decode_parser.add_argument('--skip-special-tokens', action='store_true')
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Show tokenizer information')
    info_parser.add_argument('--model', required=True, help='Tokenizer model file')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        tokenizer = FaseehTokenizer()
        tokenizer.train(
            input_files=args.input,
            model_prefix=args.model_prefix,
            vocab_size=args.vocab_size,
            model_type=args.model_type,
            character_coverage=args.character_coverage,
        )
        print(f"Tokenizer trained and saved to {args.model_prefix}.model")
    
    elif args.command == 'tokenize':
        tokenizer = FaseehTokenizer(model_file=args.model)
        if args.text:
            tokens = tokenizer.tokenize(args.text)
            print(' '.join(tokens))
        elif args.file:
            with open(args.file, 'r', encoding='utf-8') as f:
                text = f.read()
            tokens = tokenizer.tokenize(text)
            if args.output:
                with open(args.output, 'w', encoding='utf-8') as f:
                    f.write(' '.join(tokens))
            else:
                print(' '.join(tokens))
    
    elif args.command == 'encode':
        tokenizer = FaseehTokenizer(model_file=args.model)
        if args.text:
            ids = tokenizer.encode(args.text, add_special_tokens=args.add_special_tokens, 
                                max_length=args.max_length)
            print(' '.join(map(str, ids)))
        elif args.file:
            with open(args.file, 'r', encoding='utf-8') as f:
                text = f.read()
            ids = tokenizer.encode(text, add_special_tokens=args.add_special_tokens,
                                max_length=args.max_length)
            print(' '.join(map(str, ids)))
    
    elif args.command == 'decode':
        tokenizer = FaseehTokenizer(model_file=args.model)
        if args.ids:
            ids = [int(x) for x in args.ids.split(',')]
            text = tokenizer.decode(ids, skip_special_tokens=args.skip_special_tokens)
            print(text)
        elif args.file:
            with open(args.file, 'r') as f:
                ids = [int(line.strip()) for line in f if line.strip()]
            text = tokenizer.decode(ids, skip_special_tokens=args.skip_special_tokens)
            print(text)
    
    elif args.command == 'info':
        tokenizer = FaseehTokenizer(model_file=args.model)
        print(f"Tokenizer Information:")
        print(f"  Model file: {args.model}")
        print(f"  Vocabulary size: {tokenizer.get_vocab_size()}")
        print(f"  Special tokens: {len(tokenizer.get_special_tokens())}")
        specials = list(tokenizer.get_special_tokens().keys())[:10]
        print(f"  Sample special tokens: {specials}")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
