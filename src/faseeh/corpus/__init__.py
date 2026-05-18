"""
Faseeh Corpus Module
Handles collection, deduplication, and dialect tagging of Arabic text data.
"""

import os
import hashlib
import json
from pathlib import Path
from typing import List, Optional, Dict
import re

import numpy as np
from datasketch import MinHash, MinHashLSH
from tqdm.auto import tqdm

from faseeh.corpus.collector import ArabicCorpusCollector
from faseeh.corpus.deduplicator import ArabicDeduplicator
from faseeh.corpus.dialect_tagger import ArabicDialectTagger


class ArabicCorpusPipeline:
    """Main pipeline for processing Arabic corpus data."""
    
    def __init__(
        self,
        data_dir: str = "./data",
        dialect_model_path: Optional[str] = None,
        minhash_num_perm: int = 128,
        minhash_threshold: float = 0.85,
    ):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.collector = ArabicCorpusCollector()
        self.deduplicator = ArabicDeduplicator(
            num_perm=minhash_num_perm,
            threshold=minhash_threshold
        )
        self.dialect_tagger = ArabicDialectTagger(model_path=dialect_model_path)
        
        # Directory structure
        self.raw_dir = self.data_dir / "raw"
        self.deduped_dir = self.data_dir / "deduped"
        self.corpus_dir = self.data_dir / "corpus"
        
        for dir_path in [self.raw_dir, self.deduped_dir, self.corpus_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def collect(
        self,
        sources: List[str] = None,
        languages: List[str] = ["ar"],
        max_docs_per_source: Optional[int] = None,
    ) -> Path:
        """Collect Arabic text from various sources."""
        if sources is None:
            sources = ["commoncrawl", "oscar", "wikipedia"]
            
        print(f"Collecting Arabic corpus from sources: {sources}")
        output_path = self.raw_dir / "collected.jsonl"
        
        self.collector.collect(
            sources=sources,
            languages=languages,
            max_docs_per_source=max_docs_per_source,
            output_path=output_path
        )
        
        return output_path
    
    def deduplicate(
        self,
        input_path: Path,
        output_path: Optional[Path] = None,
        batch_size: int = 10000,
    ) -> Path:
        """Remove near-duplicate documents using MinHash LSH."""
        if output_path is None:
            output_path = self.deduped_dir / "deduplicated.jsonl"
            
        print(f"Deduplicating corpus: {input_path} -> {output_path}")
        self.deduplicator.deduplicate(
            input_path=input_path,
            output_path=output_path,
            batch_size=batch_size
        )
        
        return output_path
    
    def tag_dialects(
        self,
        input_path: Path,
        output_path: Optional[Path] = None,
        batch_size: int = 1000,
    ) -> Path:
        """Tag each document with dialect classification."""
        if output_path is None:
            output_path = self.corpus_dir / "tagged_corpus.jsonl"
            
        print(f"Tagging dialects: {input_path} -> {output_path}")
        self.dialect_tagger.tag_corpus(
            input_path=input_path,
            output_path=output_path,
            batch_size=batch_size
        )
        
        return output_path
    
    def run_full_pipeline(
        self,
        sources: List[str] = None,
        languages: List[str] = ["ar"],
        max_docs_per_source: Optional[int] = None,
    ) -> Path:
        """Run the complete corpus processing pipeline."""
        # Step 1: Collect
        collected_path = self.collect(
            sources=sources,
            languages=languages,
            max_docs_per_source=max_docs_per_source,
        )
        
        # Step 2: Deduplicate
        deduped_path = self.deduplicate(
            input_path=collected_path,
        )
        
        # Step 3: Tag dialects
        tagged_path = self.tag_dialects(
            input_path=deduped_path,
        )
        
        print(f"Corpus pipeline completed. Final output: {tagged_path}")
        return tagged_path


def main():
    """CLI entry point for corpus processing."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Process Arabic corpus for Faseeh")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["commoncrawl", "oscar", "wikipedia"],
        help="Data sources to collect from"
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["ar"],
        help="Language codes to collect"
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        help="Maximum documents per source"
    )
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Directory for data storage"
    )
    parser.add_argument(
        "--skip-collect",
        action="store_true",
        help="Skip collection step"
    )
    parser.add_argument(
        "--skip-dedup",
        action="store_true",
        help="Skip deduplication step"
    )
    parser.add_argument(
        "--skip-tag",
        action="store_true",
        help="Skip dialect tagging step"
    )
    
    args = parser.parse_args()
    
    pipeline = ArabicCorpusPipeline(data_dir=args.data_dir)
    
    if args.skip_collect:
        collected_path = pipeline.raw_dir / "collected.jsonl"
        if not collected_path.exists():
            raise FileNotFoundError(f"Collected data not found at {collected_path}")
    else:
        collected_path = pipeline.collect(
            sources=args.sources,
            languages=args.languages,
            max_docs_per_source=args.max_docs,
        )
    
    if args.skip_dedup:
        deduped_path = pipeline.deduped_dir / "deduplicated.jsonl"
        if not deduped_path.exists():
            raise FileNotFoundError(f"Deduplicated data not found at {deduped_path}")
    else:
        deduped_path = pipeline.deduplicate(input_path=collected_path)
    
    if args.skip_tag:
        tagged_path = pipeline.corpus_dir / "tagged_corpus.jsonl"
        if not tagged_path.exists():
            raise FileNotFoundError(f"Tagged corpus not found at {tagged_path}")
    else:
        tagged_path = pipeline.tag_dialects(input_path=deduped_path)
    
    print(f"Pipeline completed successfully. Output: {tagged_path}")


if __name__ == "__main__":
    main()
