"""
Hugging Face Dataset Integration for Faseeh
Handles loading and preprocessing of Arabic datasets for training.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Callable
import torch
from torch.utils.data import Dataset
import numpy as np
from datasets import load_dataset, Dataset as HFDataset, concatenate_datasets
import hashlib
from tqdm.auto import tqdm

from ..tokenizer import FaseehTokenizer
from ..data.provenance import DataProvenanceTracker


class ArabicDataset(Dataset):
    """Dataset for Arabic text processing."""
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: FaseehTokenizer,
        max_length: int = 4096,
        split: str = "train",
        overwrite_cache: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        
        # Load and preprocess data
        self.examples = self._load_and_process_data(data_path, overwrite_cache)
        
        # Track data provenance
        self.provenance_tracker = DataProvenanceTracker()
        self.provenance_tracker.add_source(str(data_path), split=split, num_examples=len(self.examples))
    
    def _load_and_process_data(
        self,
        data_path: Union[str, Path],
        overwrite_cache: bool = False,
    ) -> List[Dict[str, Any]]:
        """Load data from various formats and convert to training examples."""
        data_path = Path(data_path)
        
        # Check for cached processed data
        cache_dir = data_path.parent / ".cache" / data_path.stem
        cache_file = cache_dir / f"{self.split}_processed.pt"
        
        if cache_dir.exists() and cache_file.exists() and not overwrite_cache:
            print(f"Loading cached dataset from {cache_file}")
            return torch.load(cache_file)
        
        # Load raw data
        if data_path.is_file():
            raw_examples = self._load_file(data_path)
        elif data_path.is_dir():
            raw_examples = self._load_directory(data_path)
        else:
            # Try to load as Hugging Face dataset name
            try:
                hf_dataset = load_dataset(str(data_path), split=self.split)
                raw_examples = [{"text": example["text"]} for example in hf_dataset if "text" in example]
            except Exception:
                # Try to load from disk
                try:
                    hf_dataset = load_dataset("json", data_files=str(data_path / "*.jsonl"), split=self.split)
                    raw_examples = [{"text": example["text"]} for example in hf_dataset if "text" in example]
                except Exception as e:
                    raise ValueError(f"Could not load data from {data_path}: {e}")
        
        # Process examples
        processed_examples = self._process_examples(raw_examples)
        
        # Cache processed data
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(processed_examples, cache_file)
        print(f"Cached processed dataset to {cache_file}")
        
        return processed_examples
    
    def _load_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load examples from a single file."""
        examples = []
        
        if file_path.suffix == '.jsonl':
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f):
                    try:
                        example = json.loads(line.strip())
                        if 'text' in example:
                            examples.append(example)
                        elif 'content' in example:
                            examples.append({'text': example['content']})
                    except json.JSONDecodeError:
                        print(f"Warning: Skipping invalid JSON line {line_num + 1} in {file_path}")
                        continue
        
        elif file_path.suffix == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict) and 'text' in item:
                            examples.append(item)
                        elif isinstance(item, str):
                            examples.append({'text': item})
                elif isinstance(data, dict) and 'text' in data:
                    examples.append(data)
        
        elif file_path.suffix == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f):
                    text = line.strip()
                    if text:
                        examples.append({'text': text, 'line_number': line_num + 1})
        
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
        
        return examples
    
    def _load_directory(self, dir_path: Path) -> List[Dict[str, Any]]:
        """Load examples from all files in a directory."""
        examples = []
        
        # Look for common data files
        patterns = ['*.jsonl', '*.json', '*.txt', '*.csv']
        files = []
        for pattern in patterns:
            files.extend(dir_path.glob(pattern))
        
        for file_path in files:
            try:
                file_examples = self._load_file(file_path)
                examples.extend(file_examples)
                print(f"Loaded {len(file_examples)} examples from {file_path.name}")
            except Exception as e:
                print(f"Warning: Could not load {file_path}: {e}")
                continue
        
        return examples
    
    def _process_examples(self, raw_examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process raw examples into training format."""
        processed = []
        
        for example in tqdm(raw_examples, desc="Processing examples"):
            text = example.get('text', '')
            if not text or not text.strip():
                continue
            
            # Basic preprocessing
            processed_text = self._preprocess_text(text)
            
            if not processed_text:
                continue
            
            # Tokenize
            try:
                tokenized = self.tokenizer.encode(
                    processed_text,
                    add_special_tokens=False,  # We'll handle special tokens separately
                    max_length=self.max_length,
                    truncation=True,
                )
                
                # Create training example (language modeling: predict next token)
                if len(tokenized) > 1:  # Need at least 2 tokens for input/target
                    input_ids = tokenized[:-1]  # All but last token
                    labels = tokenized[1:]      # All but first token
                    
                    processed_example = {
                        'input_ids': input_ids,
                        'labels': labels,
                        'attention_mask': [1] * len(input_ids),
                    }
                    
                    # Preserve metadata
                    for key, value in example.items():
                        if key not in ['text', 'content']:
                            processed_example[key] = value
                    
                    processed.append(processed_example)
                    
            except Exception as e:
                print(f"Warning: Could not tokenize example: {e}")
                continue
        
        return processed
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess Arabic text for training."""
        if not text:
            return ""
        
        # Remove excessive whitespace
        import re
        text = re.sub(r'\\s+', ' ', text)
        
        # Remove control characters except newline and tab
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
        
        # Normalize Arabic text (basic normalization)
        text = text.replace('\u0640', '')  # Remove tatweel/kashida
        
        # Optional: remove diacritics for more robust training
        # text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
        
        return text.strip()
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        example = self.examples[idx]
        
        # Convert to tensors
        item = {
            'input_ids': torch.tensor(example['input_ids'], dtype=torch.long),
            'labels': torch.tensor(example['labels'], dtype=torch.long),
            'attention_mask': torch.tensor(example['attention_mask'], dtype=torch.long),
        }
        
        return item
    
    def get_provenance_info(self) -> Dict[str, Any]:
        """Get data provenance information."""
        return self.provenance_tracker.get_info()


class ArabicStreamingDataset(Dataset):
    """Streaming dataset for large Arabic corpora that don't fit in memory."""
    
    def __init__(
        self,
        data_files: Union[str, List[str]],
        tokenizer: FaseehTokenizer,
        max_length: int = 4096,
        shuffle_buffer: int = 10000,
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        
        if isinstance(data_files, str):
            data_files = [data_files]
        
        self.data_files = [Path(f) for f in data_files]
        self._file_iterators = None
        self._buffer = []
        self._buffer_pos = 0
        self._epoch = 0
        
        # Initialize file iterators
        self._reset_epoch()
    
    def _reset_epoch(self):
        """Reset epoch and shuffle file order."""
        import random
        random.seed(self.seed + self._epoch)
        
        # Shuffle files
        shuffled_files = self.data_files.copy()
        random.shuffle(shuffled_files)
        
        # Create iterators for each file
        self._file_iterators = []
        for file_path in shuffled_files:
            try:
                iterator = self._create_file_iterator(file_path)
                self._file_iterators.append(iterator)
            except Exception as e:
                print(f"Warning: Could not create iterator for {file_path}: {e}")
                continue
        
        # Shuffle the iterators
        random.shuffle(self._file_iterators)
        
        # Reset buffer
        self._buffer = []
        self._buffer_pos = 0
        self._epoch += 1
    
    def _create_file_iterator(self, file_path: Path):
        """Create an iterator for a single file."""
        if file_path.suffix == '.jsonl':
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f):
                    try:
                        example = json.loads(line.strip())
                        if 'text' in example and example['text'].strip():
                            yield example
                    except json.JSONDecodeError:
                        continue
        elif file_path.suffix == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict) and 'text' in item and item['text'].strip():
                            yield item
                        elif isinstance(item, str) and item.strip():
                            yield {'text': item}
                elif isinstance(data, dict) and 'text' in data and data['text'].strip():
                    yield data
        elif file_path.suffix == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f):
                    text = line.strip()
                    if text:
                        yield {'text': text, 'line_number': line_num + 1}
        else:
            raise ValueError(f"Unsupported file format for streaming: {file_path.suffix}")
    
    def _fill_buffer(self):
        """Fill the buffer with examples from file iterators."""
        self._buffer = []
        
        # Try to fill buffer from all iterators
        active_iterators = []
        for iterator in self._file_iterators:
            try:
                # Get up to shuffle_buffer examples from this iterator
                examples_from_this = []
                for _ in range(min(self.shuffle_buffer // max(len(self._file_iterators), 1), self.shuffle_buffer)):
                    try:
                        example = next(iterator)
                        examples_from_this.append(example)
                    except StopIteration:
                        break  # This iterator is exhausted
                    except Exception as e:
                        print(f"Warning: Error reading from iterator: {e}")
                        break
                
                if examples_from_this:
                    active_iterators.append((iterator, examples_from_this))
            except Exception as e:
                print(f"Warning: Error with iterator: {e}")
                continue
        
        # If we have active iterators, shuffle and add to buffer
        if active_iterators:
            # Flatten all examples
            all_examples = []
            for iterator, examples in active_iterators:
                all_examples.extend(examples)
            
            # Shuffle examples
            import random
            random.shuffle(all_examples)
            
            # Add to buffer
            self._buffer = all_examples
            self._buffer_pos = 0
    
    def __len__(self):
        # For streaming dataset, length is unknown
        # Return a large number or estimate based on file sizes
        return 1000000  # Placeholder
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # For streaming datasets, we ignore idx and get next example
        return self._get_next_example()
    
    def _get_next_example(self) -> Dict[str, Any]:
        """Get the next example from the buffer, refilling if necessary."""
        # Refill buffer if needed
        if self._buffer_pos >= len(self._buffer):
            self._fill_buffer()
            
            # If buffer is still empty after refill, we might be at end of epoch
            if len(self._buffer) == 0:
                # Reset epoch and try again
                self._reset_epoch()
                if len(self._buffer) == 0:
                    raise StopIteration("No more data available")
        
        # Get example from buffer
        raw_example = self._buffer[self._buffer_pos]
        self._buffer_pos += 1
        
        # Process the example (same as ArabicDataset)
        text = raw_example.get('text', '')
        if not text or not text.strip():
            # Skip empty text and get next
            return self._get_next_example()
        
        processed_text = self._preprocess_text(text)
        if not processed_text:
            return self._get_next_example()
        
        # Tokenize
        try:
            tokenized = self.tokenizer.encode(
                processed_text,
                add_special_tokens=False,
                max_length=self.max_length,
                truncation=True,
            )
            
            if len(tokenized) > 1:
                input_ids = tokenized[:-1]
                labels = tokenized[1:]
                
                return {
                    'input_ids': torch.tensor(input_ids, dtype=torch.long),
                    'labels': torch.tensor(labels, dtype=torch.long),
                    'attention_mask': torch.tensor([1] * len(input_ids), dtype=torch.long),
                }
            else:
                # Skip single token examples
                return self._get_next_example()
                
        except Exception as e:
            print(f"Warning: Could not tokenize example in streaming dataset: {e}")
            return self._get_next_example()
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess Arabic text for training (shared with ArabicDataset)."""
        if not text:
            return ""
        
        import re
        text = re.sub(r'\\s+', ' ', text)
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
        text = text.replace('\u0640', '')  # Remove tatweel/kashida
        
        return text.strip()


def create_dataloader(
    dataset: Union[ArabicDataset, ArabicStreamingDataset],
    batch_size: int = 2,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
    collate_fn: Optional[callable] = None,
) -> torch.utils.data.DataLoader:
    """Create a DataLoader for Arabic datasets."""
    
    def arabic_collate_fn(batch):
        """Collate function that handles variable-length sequences."""
        # Find max length in batch
        max_len = max(len(item['input_ids']) for item in batch)
        
        # Pad sequences
        input_ids = []
        labels = []
        attention_mask = []
        
        for item in batch:
            seq_len = len(item['input_ids'])
            padding_len = max_len - seq_len
            
            # Pad input_ids and labels with pad_token_id (0)
            padded_input = item['input_ids'].tolist() + [0] * padding_len
            padded_labels = item['labels'].tolist() + [-100] * padding_len  # -100 is ignore index for loss
            padded_mask = item['attention_mask'].tolist() + [0] * padding_len
            
            input_ids.append(padded_input)
            labels.append(padded_labels)
            attention_mask.append(padded_mask)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
        }
    
    if collate_fn is None:
        collate_fn = arabic_collate_fn
    
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )


def load_and_cache_examples(
    data_path: Union[str, Path],
    tokenizer: FaseehTokenizer,
    max_length: int = 4096,
    overwrite_cache: bool = False,
    mode: str = "train",
) -> ArabicDataset:
    """Convenience function to load and cache examples."""
    return ArabicDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_length=max_length,
        split=mode,
        overwrite_cache=overwrite_cache,
    )


if __name__ == "__main__":
    # Example usage
    print("ArabicDataset module loaded successfully!")
    print("Use ArabicDataset or ArabicStreamingDataset for training data loading.")
