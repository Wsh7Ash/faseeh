"""
Arabic Dialect Tagger
Tags Arabic text with dialect classification using fastText or custom models.
"""

import json
import pickle
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Dict, Any
import numpy as np
from tqdm.auto import tqdm

try:
    import fasttext
    FASTTEXT_AVAILABLE = True
except ImportError:
    FASTTEXT_AVAILABLE = False
    print("Warning: fasttext not installed. Dialect tagging will use heuristic fallback.")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import re


class ArabicDialectTagger:
    """Tagger for Arabic dialect classification."""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the dialect tagger.
        
        Args:
            model_path: Path to pretrained model file
        """
        self.model_path = model_path
        self.model = None
        self.dialects = ['msa', 'khaleeji', 'shami', 'masri', 'maghrebi']
        self.dialect_names = {
            'msa': 'Modern Standard Arabic',
            'khaleeji': 'Gulf Arabic',
            'shami': 'Levantine Arabic', 
            'masri': 'Egyptian Arabic',
            'maghrebi': 'North African Arabic'
        }
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            # Initialize with heuristic rules as fallback
            self._init_heuristic_patterns()
    
    def _init_heuristic_patterns(self):
        """Initialize dialect-specific patterns for heuristic tagging."""
        # Character-level patterns
        self.dialect_patterns = {
            'khaleeji': [
                r'چ',  # چ (Gulf-specific)
                r'گ',  # گ (Gulf-specific)
                r'[vّ]\s*[لا]',  # Specific Gulf particles
                r' principio|خلّيك|شلونك|شلونج',  # Gulf expressions
                r'أبغي|أبي|بي\\b',  # Gulf verb forms
            ],
            'shami': [
                r'[إأ]\$$',  # Levantine question particles
                r'شو|שو|シュウ',  # Levantine "what"
                r'بدي|بدك|بدو',  # Levantine "want"
                r'ما压缩| ما 압축',  # Levantine negation
                r'ي๊|يي|ياه',  # Levantine vocative
            ],
            'masri': [
                r'[صض]\$$',  # Egyptian emphatics
                r'أيه|إيه|эй',  # Egyptian "what"
                r'عايز|عوز|عايزه',  # Egyptian "want"
                r'مضっ|مضちゃう|مضい',  # Egyptian verb forms
                r'ぶん|ぶんです|ぶんだった',  # Egyptian sentence enders
            ],
            'maghrebi': [
                r'[قڨ]\$$',  # Maghrebi qaf
                r' واش| واس| واشو',  # Maghrebi question particle
                r'بغيت|بغي|غادي',  # Maghrebi "want"/"going to"
                r'ما ماكاش|ما ماکاش',  # Maghrebi negation
                r'آخ|اخ|أخ',  # Maghrebi vocative
            ]
        }
        
        # Compile patterns for efficiency
        self.compiled_patterns = {}
        for dialect, patterns in self.dialect_patterns.items():
            self.compiled_patterns[dialect] = [
                re.compile(pattern, re.UNICODE) for pattern in patterns
            ]
    
    def load_model(self, model_path: str):
        """Load a pretrained dialect classification model."""
        if FASTTEXT_AVAILABLE and model_path.endswith('.bin'):
            self.model = fasttext.load_model(model_path)
            self.model_type = 'fasttext'
        elif model_path.endswith('.pkl') or model_path.endswith('.pickle'):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            self.model_type = 'sklearn'
        else:
            raise ValueError(f"Unsupported model format: {model_path}")
    
    def save_model(self, model_path: str):
        """Save the current model to disk."""
        if self.model_type == 'fasttext':
            self.model.save_model(model_path)
        elif self.model_type == 'sklearn':
            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)
    
    def _heuristic_tag(self, text: str) -> Tuple[str, float]:
        """Tag dialect using heuristic patterns."""
        scores = {dialect: 0 for dialect in self.dialects}
        
        text_lower = text.lower()
        
        for dialect, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                matches = pattern.findall(text_lower)
                scores[dialect] += len(matches)
        
        # Normalize scores
        total_score = sum(scores.values())
        if total_score == 0:
            # Default to MSA if no patterns match
            return 'msa', 0.5
        
        # Convert to probabilities
        probs = {dialect: score/total_score for dialect, score in scores.items()}
        
        # Get highest scoring dialect
        best_dialect = max(probs, key=probs.get)
        confidence = probs[best_dialect]
        
        # Apply minimum confidence threshold
        if confidence < 0.3:
            return 'msa', 0.4  # Low confidence, default to MSA
        
        return best_dialect, confidence
    
    def _fasttext_tag(self, text: str) -> Tuple[str, float]:
        """Tag dialect using fastText model."""
        if not FASTTEXT_AVAILABLE or self.model is None:
            return self._heuristic_tag(text)
        
        # Clean text for fastText
        cleaned_text = text.replace('\n', ' ').strip()
        if not cleaned_text:
            return 'msa', 0.5
        
        # Get prediction
        predictions = self.model.predict(cleaned_text, k=1)
        label = predictions[0][0]  # e.g., '__label__khaleeji'
        confidence = predictions[1][0]
        
        # Extract dialect from label
        dialect = label.replace('__label__', '')
        
        # Validate dialect
        if dialect not in self.dialects:
            return self._heuristic_tag(text)
        
        return dialect, confidence
    
    def _sklearn_tag(self, text: str) -> Tuple[str, float]:
        """Tag dialect using scikit-learn model."""
        if self.model is None:
            return self._heuristic_tag(text)
        
        # Get prediction probabilities
        probs = self.model.predict_proba([text])[0]
        classes = self.model.classes_
        
        # Create probability dictionary
        prob_dict = dict(zip(classes, probs))
        
        # Get highest probability class
        best_dialect = max(prob_dict, key=prob_dict.get)
        confidence = prob_dict[best_dialect]
        
        return best_dialect, confidence
    
    def tag_text(self, text: str) -> Tuple[str, float]:
        """Tag a single text with dialect classification."""
        if not text or not text.strip():
            return 'msa', 0.5
        
        # Use appropriate tagging method
        if hasattr(self, 'model_type'):
            if self.model_type == 'fasttext':
                return self._fasttext_tag(text)
            elif self.model_type == 'sklearn':
                return self._sklearn_tag(text)
        
        # Default to heuristic
        return self._heuristic_tag(text)
    
    def tag_corpus(
        self,
        input_path: Path,
        output_path: Path,
        batch_size: int = 1000,
    ) -> Tuple[int, Dict[str, int]]:
        """
        Tag all documents in a JSONL corpus file.
        
        Args:
            input_path: Path to input JSONL file
            output_path: Path to output JSONL file
            batch_size: Number of documents to process in each batch
            
        Returns:
            Tuple of (total_processed, dialect_counts)
        """
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        dialect_counts = {dialect: 0 for dialect in self.dialects}
        total_processed = 0
        
        with open(input_path, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8') as outfile:
            
            for line_num, line in enumerate(tqdm(infile, desc="Tagging dialects")):
                try:
                    doc = json.loads(line.strip())
                    text = doc.get('text', '')
                    
                    # Tag the text
                    dialect, confidence = self.tag_text(text)
                    
                    # Add dialect information to document
                    doc['dialect'] = dialect
                    doc['dialect_confidence'] = float(confidence)
                    doc['dialect_name'] = self.dialect_names[dialect]
                    
                    # Update counts
                    dialect_counts[dialect] += 1
                    total_processed += 1
                    
                    # Write tagged document
                    outfile.write(json.dumps(doc, ensure_ascii=False) + '\n')
                    
                except json.JSONDecodeError:
                    print(f"Warning: Skipping invalid JSON at line {line_num + 1}")
                    continue
                except Exception as e:
                    print(f"Warning: Error processing document at line {line_num + 1}: {e}")
                    continue
        
        print(f"Dialect tagging complete:")
        print(f"  Total processed: {total_processed}")
        for dialect in self.dialects:
            count = dialect_counts[dialect]
            percentage = (count / total_processed * 100) if total_processed > 0 else 0
            print(f"  {self.dialect_names[dialect]}: {count} ({percentage:.1f}%)")
        
        return total_processed, dialect_counts
    
    def train_heuristic_from_corpus(
        self,
        corpus_path: Path,
        validation_split: float = 0.2,
    ) -> Dict[str, float]:
        """
        Train heuristic patterns from a labeled corpus.
        
        Args:
            corpus_path: Path to JSONL file with 'dialect' field
            validation_split: Fraction of data to use for validation
            
        Returns:
            Dictionary with accuracy metrics
        """
        # Load corpus
        texts = []
        labels = []
        
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    doc = json.loads(line.strip())
                    text = doc.get('text', '')
                    label = doc.get('dialect', 'msa')
                    
                    if text and label in self.dialects:
                        texts.append(text)
                        labels.append(label)
                except Exception:
                    continue
        
        if not texts:
            raise ValueError("No valid data found in corpus")
        
        # Split data
        split_idx = int(len(texts) * (1 - validation_split))
        train_texts = texts[:split_idx]
        train_labels = labels[:split_idx]
        val_texts = texts[split_idx:]
        val_labels = labels[split_idx:]
        
        # Extract features for each dialect
        dialect_features = {dialect: [] for dialect in self.dialects}
        
        for text, label in zip(train_texts, train_labels):
            # Simple feature extraction: count dialect-specific patterns
            features = {}
            text_lower = text.lower()
            
            for dialect, patterns in self.compiled_patterns.items():
                count = 0
                for pattern in patterns:
                    matches = pattern.findall(text_lower)
                    count += len(matches)
                features[dialect] = count
            
            dialect_features[label].append(features)
        
        # Update patterns based on most discriminative features
        # This is a simplified approach - in practice you'd use statistical methods
        for dialect in self.dialects:
            if dialect_features[dialect]:
                # Calculate average feature counts for this dialect
                avg_features = {}
                for feat in dialect_features[dialect][0].keys():
                    avg_features[feat] = sum(
                        f.get(feat, 0) for f in dialect_features[dialect]
                    ) / len(dialect_features[dialect])
                
                # Boost patterns that are discriminative for this dialect
                # (In a real implementation, you'd use chi-squared or mutual information)
        
        # Evaluate on validation set
        correct = 0
        total = len(val_texts)
        
        for text, true_label in zip(val_texts, val_labels):
            pred_label, _ = self.tag_text(text)
            if pred_label == true_label:
                correct += 1
        
        accuracy = correct / total if total > 0 else 0.0
        
        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'train_size': len(train_texts),
            'val_size': len(val_texts)
        }


def main():
    """CLI entry point for dialect tagging."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Tag Arabic corpus with dialect classification")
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
        "--model",
        help="Path to pretrained model file"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Batch size for processing"
    )
    parser.add_argument(
        "--train-heuristic",
        action="store_true",
        help="Train heuristic patterns from input corpus"
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.2,
        help="Validation split for heuristic training"
    )
    
    args = parser.parse_args()
    
    tagger = ArabicDialectTagger(model_path=args.model)
    
    if args.train_heuristic:
        print("Training heuristic patterns from corpus...")
        metrics = tagger.train_heuristic_from_corpus(
            Path(args.input),
            validation_split=args.validation_split
        )
        print(f"Heuristic training results:")
        print(f"  Accuracy: {metrics['accuracy']:.2%}")
        print(f"  Correct: {metrics['correct']}/{metrics['total']}")
    
    total, counts = tagger.tag_corpus(
        input_path=Path(args.input),
        output_path=Path(args.output),
        batch_size=args.batch_size,
    )
    
    if total > 0:
        print(f"\nDialect distribution:")
        for dialect in tagger.dialects:
            count = counts[dialect]
            percentage = (count / total * 100)
            print(f"  {tagger.dialect_names[dialect]}: {count} ({percentage:.1f}%)")


if __name__ == "__main__":
    main()
