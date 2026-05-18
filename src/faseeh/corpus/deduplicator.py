"""
Arabic Deduplicator
Removes near-duplicate documents using MinHash and LSH.
"""

import hashlib
import json
from pathlib import Path
from typing import Iterator, Optional, Tuple, List
import numpy as np

from datasketch import MinHash, MinHashLSH
from tqdm.auto import tqdm


class ArabicDeduplicator:
    """Deduplicator for Arabic text using MinHash LSH."""
    
    def __init__(
        self,
        num_perm: int = 128,
        threshold: float = 0.85,
        shingle_size: int = 5,
    ):
        """
        Initialize the deduplicator.
        
        Args:
            num_perm: Number of permutation functions for MinHash
            threshold: Similarity threshold for considering documents as duplicates
            shingle_size: Size of shingles for text processing
        """
        self.num_perm = num_perm
        self.threshold = threshold
        self.shingle_size = shingle_size
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.minhash_storage = {}  # Store MinHash objects for retrieval
    
    def _get_text_shingles(self, text: str) -> List[str]:
        """Convert text to shingles for MinHash."""
        # Normalize Arabic text
        text = self._normalize_arabic_text(text)
        
        # Generate shingles
        shingles = []
        for i in range(len(text) - self.shingle_size + 1):
            shingle = text[i:i + self.shingle_size]
            shingles.append(shingle)
        
        return shingles
    
    def _normalize_arabic_text(self, text: str) -> str:
        """Normalize Arabic text for better deduplication."""
        # Remove diacritics (tashkeel) for more robust matching
        import re
        # Remove Arabic diacritics
        text = re.sub(r'[\u064B-\u065F\u0670\u0640]', '', text)
        
        # Normalize various forms of Alef
        text = re.sub(r'[\u0622\u0623\u0625]', '\u0627', text)
        
        # Normalize Teh Marbuta to Heh
        text = re.sub(r'\u0629', '\u0647', text)
        
        # Normalize Yeh forms
        text = re.sub(r'[\u0649\u064A]', '\u064A', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _create_minhash(self, text: str) -> MinHash:
        """Create a MinHash object for the given text."""
        m = MinHash(num_perm=self.num_perm)
        shingles = self._get_text_shingles(text)
        
        for shingle in shingles:
            m.update(shingle.encode('utf-8'))
        
        return m
    
    def deduplicate(
        self,
        input_path: Path,
        output_path: Path,
        batch_size: int = 10000,
    ) -> Tuple[int, int]:
        """
        Deduplicate a JSONL file containing Arabic documents.
        
        Args:
            input_path: Path to input JSONL file
            output_path: Path to output JSONL file
            batch_size: Number of documents to process in each batch
            
        Returns:
            Tuple of (total_processed, duplicates_removed)
        """
        self.lsh.clear()
        self.minhash_storage.clear()
        
        total_processed = 0
        duplicates_removed = 0
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(input_path, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8') as outfile:
            
                batch = []
                for line_num, line in enumerate(tqdm(infile, desc="Processing documents")):
                    try:
                        doc = json.loads(line.strip())
                        text = doc.get('text', '')
                        
                        if not text.strip():
                            # Write empty documents as-is
                            outfile.write(line)
                            total_processed += 1
                            continue
                        
                        # Create MinHash for this document
                        minhash = self._create_minhash(text)
                        doc_id = doc.get('id', f"doc_{line_num}")
                        
                        # Check for duplicates
                        duplicates = self.lsh.query(minhash)
                        
                        is_duplicate = False
                        for dup_id in duplicates:
                            if dup_id in self.minhash_storage:
                                # Compare with stored MinHash to confirm
                                stored_minhash = self.minhash_storage[dup_id]
                                similarity = minhash.jaccard(stored_minhash)
                                if similarity >= self.threshold:
                                    is_duplicate = True
                                    break
                        
                        if not is_duplicate:
                            # Add to LSH index and storage
                            self.lsh.insert(doc_id, minhash)
                            self.minhash_storage[doc_id] = minhash
                            
                            # Write document to output
                            outfile.write(line)
                            total_processed += 1
                        else:
                            duplicates_removed += 1
                            
                    except json.JSONDecodeError:
                        print(f"Warning: Skipping invalid JSON at line {line_num + 1}")
                        continue
                    except Exception as e:
                        print(f"Warning: Error processing document at line {line_num + 1}: {e}")
                        continue
        
        print(f"Deduplication complete:")
        print(f"  Total processed: {total_processed}")
        print(f"  Duplicates removed: {duplicates_removed}")
        print(f"  Unique documents: {total_processed - duplicates_removed}")
        
        return total_processed, duplicates_removed
    
    def estimate_duplicates(
        self,
        input_path: Path,
        sample_size: int = 10000,
    ) -> float:
        """
        Estimate duplication rate by sampling.
        
        Args:
            input_path: Path to input JSONL file
            sample_size: Number of documents to sample
            
        Returns:
            Estimated duplication rate (0.0 to 1.0)
        """
        self.lsh.clear()
        self.minhash_storage.clear()
        
        sampled = 0
        duplicates_found = 0
        
        with open(input_path, 'r', encoding='utf-8') as infile:
            for line_num, line in enumerate(infile):
                if sampled >= sample_size:
                    break
                
                try:
                    doc = json.loads(line.strip())
                    text = doc.get('text', '')
                    
                    if not text.strip():
                        continue
                    
                    minhash = self._create_minhash(text)
                    doc_id = f"sample_{line_num}"
                    
                    duplicates = self.lsh.query(minhash)
                    is_duplicate = False
                    
                    for dup_id in duplicates:
                        if dup_id in self.minhash_storage:
                            stored_minhash = self.minhash_storage[dup_id]
                            similarity = minhash.jaccard(stored_minhash)
                            if similarity >= self.threshold:
                                is_duplicate = True
                                break
                    
                    if not is_duplicate:
                        self.lsh.insert(doc_id, minhash)
                        self.minhash_storage[doc_id] = minhash
                    else:
                        duplicates_found += 1
                    
                    sampled += 1
                    
                except Exception:
                    continue
        
        if sampled == 0:
            return 0.0
            
        return duplicates_found / sampled


def main():
    """CLI entry point for deduplication."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Deduplicate Arabic corpus")
    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL file path"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL file path"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Similarity threshold for duplicates (0.0-1.0)"
    )
    parser.add_argument(
        "--num-perm",
        type=int,
        default=128,
        help="Number of permutations for MinHash"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10000,
        help="Batch size for processing"
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Only estimate duplication rate without processing"
    )
    
    args = parser.parse_args()
    
    deduplicator = ArabicDeduplicator(
        threshold=args.threshold,
        num_perm=args.num_perm
    )
    
    if args.estimate_only:
        est_rate = deduplicator.estimate_duplicates(Path(args.input))
        print(f"Estimated duplication rate: {est_rate:.2%}")
    else:
        total, duplicates = deduplicator.deduplicate(
            input_path=Path(args.input),
            output_path=Path(args.output),
            batch_size=args.batch_size,
        )
        
        if total > 0:
            print(f"Duplication rate: {duplicates/total:.2%}")


if __name__ == "__main__":
    main()
