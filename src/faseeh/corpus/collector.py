"""
Arabic Corpus Collector
Collects Arabic text from various sources including Common Crawl, OSCAR, and Wikipedia.
"""

import json
import gzip
import requests
from pathlib import Path
from typing import Iterator, List, Optional, Dict, Any
import hashlib
from tqdm.auto import tqdm
import wikipedia
import datasets


class ArabicCorpusCollector:
    """Collector for Arabic text corpora from multiple sources."""
    
    def __init__(self, cache_dir: str = "./.cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Source configurations
        self.sources = {
            "commoncrawl": self._collect_commoncrawl,
            "oscar": self._collect_oscar,
            "wikipedia": self._collect_wikipedia,
            "tashkeela": self._collect_tashkeela,
            "opus": self._collect_opus,
        }
    
    def collect(
        self,
        sources: List[str],
        languages: List[str] = ["ar"],
        max_docs_per_source: Optional[int] = None,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Collect Arabic text from specified sources."""
        if output_path is None:
            output_path = Path("./data/collected.jsonl")
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as outfile:
            for source in sources:
                if source not in self.sources:
                    print(f"Warning: Unknown source '{source}', skipping")
                    continue
                
                print(f"Collecting from {source}...")
                collector_func = self.sources[source]
                
                try:
                    count = 0
                    for doc in collector_func(languages, max_docs_per_source):
                        # Add source metadata
                        doc["source"] = source
                        # Generate document ID if not present
                        if "id" not in doc:
                            content_hash = hashlib.md5(
                                doc["text"].encode("utf-8")
                            ).hexdigest()
                            doc["id"] = f"{source}_{content_hash}"
                        
                        # Write as JSONL
                        outfile.write(json.dumps(doc, ensure_ascii=False) + "\n")
                        count += 1
                        
                        if max_docs_per_source and count >= max_docs_per_source:
                            break
                            
                except Exception as e:
                    print(f"Error collecting from {source}: {e}")
                    continue
        
        print(f"Collection complete. Output saved to {output_path}")
        return output_path
    
    def _collect_commoncrawl(
        self, 
        languages: List[str], 
        max_docs: Optional[int] = None
    ) -> Iterator[Dict[str, Any]]:
        """Collect from Common Crawl Arabic subset."""
        # Using Hugging Face datasets for Common Crawl
        try:
            dataset = datasets.load_dataset(
                "commoncrawl",
                language="ar",
                streaming=True,
                trust_remote_code=True
            )
            
            for i, example in enumerate(dataset["train"]):
                if max_docs and i >= max_docs:
                    break
                
                yield {
                    "text": example.get("text", ""),
                    "url": example.get("url", ""),
                    "timestamp": example.get("timestamp", ""),
                    "language": example.get("language", "ar"),
                }
        except Exception as e:
            print(f"Failed to load Common Crawl: {e}")
            # Fallback to sample data for demonstration
            yield from self._get_sample_data("commoncrawl", max_docs)
    
    def _collect_oscar(
        self, 
        languages: List[str], 
        max_docs: Optional[int] = None
    ) -> Iterator[Dict[str, Any]]:
        """Collect from OSCAR Arabic corpus."""
        try:
            dataset = datasets.load_dataset(
                "oscar",
                "unshuffled_deduplicated_ar",
                streaming=True,
                trust_remote_code=True
            )
            
            for i, example in enumerate(dataset["train"]):
                if max_docs and i >= max_docs:
                    break
                
                yield {
                    "text": example.get("text", ""),
                    "language": "ar",
                    "source_id": example.get("id", ""),
                }
        except Exception as e:
            print(f"Failed to load OSCAR: {e}")
            yield from self._get_sample_data("oscar", max_docs)
    
    def _collect_wikipedia(
        self, 
        languages: List[str], 
        max_docs: Optional[int] = None
    ) -> Iterator[Dict[str, Any]]:
        """Collect from Arabic Wikipedia."""
        try:
            # Set Wikipedia to Arabic
            wikipedia.set_lang("ar")
            
            # Get list of article titles (limited for demo)
            # In practice, you'd use the Wikipedia API or dump
            titles = [
                "الأردن", "الإمارات", "السعودية", "الكويت", "قطر", 
                "البحرين", "عمان", "مصر", "ليبيا", "تونس", 
                "الجزائر", "المغرب", "موريتانيا", "السودان", "اليمن",
                "سوريا", "لبنان", "فلسطين", "العراق"
            ]
            
            for i, title in enumerate(titles):
                if max_docs and i >= max_docs:
                    break
                
                try:
                    page = wikipedia.page(title)
                    yield {
                        "text": page.content,
                        "title": page.title,
                        "url": page.url,
                        "language": "ar",
                        "source": "wikipedia",
                    }
                except Exception:
                    # Skip if page doesn't exist or other error
                    continue
                    
        except Exception as e:
            print(f"Failed to load Wikipedia: {e}")
            yield from self._get_sample_data("wikipedia", max_docs)
    
    def _collect_tashkeela(
        self, 
        languages: List[str], 
        max_docs: Optional[int] = None
    ) -> Iterator[Dict[str, Any]]:
        """Collect from Tashkeela diacritized corpus."""
        # Placeholder for Tashkeela implementation
        yield from self._get_sample_data("tashkeela", max_docs)
    
    def _collect_opus(
        self, 
        languages: List[str], 
        max_docs: Optional[int] = None
    ) -> Iterator[Dict[str, Any]]:
        """Collect from OPUS parallel corpora."""
        try:
            # Load a subset of OPUS data
            dataset = datasets.load_dataset(
                "opus_100",
                language_pair=("ar", "en"),
                split="train",
                streaming=True
            )
            
            for i, example in enumerate(dataset):
                if max_docs and i >= max_docs:
                    break
                
                yield {
                    "text": example.get("translation", {}).get("ar", ""),
                    "translation_en": example.get("translation", {}).get("en", ""),
                    "language": "ar",
                    "source_id": example.get("id", ""),
                }
        except Exception as e:
            print(f"Failed to load OPUS: {e}")
            yield from self._get_sample_data("opus", max_docs)
    
    def _get_sample_data(
        self, 
        source: str, 
        max_docs: Optional[int] = None
    ) -> Iterator[Dict[str, Any]]:
        """Generate sample data for demonstration purposes."""
        sample_texts = {
            "commoncrawl": [
                "الاردن دولة عربية تقع في غرب آسيا، وعاصمتها عمّان.",
                "الإمارات العربية المتحدة اتحاد يتكون من سبع إمارات بما في ذلك أبوظبي ودبي.",
                "المملكة العربية السعودية تقع في شبه الجزيرة العربية وعاصمتها الرياض."
            ],
            "oscar": [
                "الكويت دولة تقع في شمال شرق شبه الجزيرة العربية.",
                "قطر Peninsula تقع في الخليج العربي وعاصمتها الدوحة.",
                "البحرين دولة جزيرة في الخليج العربي."
            ],
            "wikipedia": [
                "عمّان هي عاصمة وأكبرเมือง في الاردن، وهي واحدة من أقدم المدن المأهولة continuamente في العالم.",
                " أبوظبي هي عاصمة الإمارات العربية المتحدة وثاني أكبر مدينة فيها بعد دبي.",
                "الرياض هي عاصمة المملكة العربية السعودية وأكبر مدنها."
            ],
            "tashkeela": [
                "الأردُن دولةٌ عَرَبِيَّةٌ تَواقِعُ فِي غَرْبِ آسِيَاءَ، وَعَاصِمَتُها عَمَّانُ.",
                "الإِمَارَاتُ العَرَبِيَّةُ المُتَّحِدَةُ اتِّحادٌ يَتَكَوَّنُ مِنْ سَبْعِ إِمَارَاتٍ",
                "المَمْلَكَةُ العَرَبِيَّةُ السُّعُودِيَّةُ تَقَعُ فِي شِبْهِ الْجَزِيرَةِ العَرَبِيَّةِ"
            ],
            "opus": [
                "هذا نص تجريبي للغة العربية.",
                "هذا مثال آخر للنص العربي.",
                "نحتاج إلى المزيد من البيانات لتدريب النموذج بشكل فعال."
            ]
        }
        
        texts = sample_texts.get(source, ["عينة نصية للاختبار."])
        
        for i, text in enumerate(texts):
            if max_docs and i >= max_docs:
                break
            
            yield {
                "text": text,
                "source": source,
                "sample": True,
                "id": f"{source}_{i}",
            }


def main():
    """CLI entry point for corpus collection."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Collect Arabic corpus data")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["commoncrawl", "oscar", "wikipedia"],
        help="Sources to collect from"
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["ar"],
        help="Language codes"
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        help="Maximum documents per source"
    )
    parser.add_argument(
        "--output",
        default="./data/collected.jsonl",
        help="Output file path"
    )
    
    args = parser.parse_args()
    
    collector = ArabicCorpusCollector()
    collector.collect(
        sources=args.sources,
        languages=args.languages,
        max_docs_per_source=args.max_docs,
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
