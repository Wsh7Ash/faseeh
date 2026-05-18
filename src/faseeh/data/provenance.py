"""
Data Provenance Tracker for Faseeh
Tracks the origin, processing history, and ethical compliance of training data.
"""

import json
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class DataSource:
    name: str
    url: str
    license: str
    language: str
    num_documents: int
    collection_date: str
    description: str


@dataclass
class ProcessingStep:
    step: str
    timestamp: str
    parameters: Dict[str, Any]
    description: str


class DataProvenanceTracker:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.sources: List[DataSource] = []
        self.processing_steps: List[ProcessingStep] = []
        self.ethics_checklist: Dict[str, bool] = {}

    def add_source(
        self,
        path: str,
        license: str = "unknown",
        split: str = "train",
        num_examples: int = 0,
    ):
        if not self.enabled:
            return
        self.sources.append(DataSource(
            name=path.split("/")[-1],
            url=path,
            license=license,
            language="ar",
            num_documents=num_examples,
            collection_date=datetime.now().isoformat(),
            description=f"Data from {path} for {split} split",
        ))

    def add_processing_step(self, step: str, parameters: Dict[str, Any], description: str = ""):
        if not self.enabled:
            return
        self.processing_steps.append(ProcessingStep(
            step=step,
            timestamp=datetime.now().isoformat(),
            parameters=parameters,
            description=description or f"Processing step: {step}",
        ))

    def log_ethics_check(self, check_name: str, passed: bool):
        self.ethics_checklist[check_name] = passed

    def get_info(self) -> Dict[str, Any]:
        return {
            "num_sources": len(self.sources),
            "num_processing_steps": len(self.processing_steps),
            "sources": [asdict(s) for s in self.sources],
            "processing_steps": [asdict(s) for s in self.processing_steps],
            "ethics_checklist": self.ethics_checklist,
        }

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.get_info(), f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.sources = [DataSource(**s) for s in data.get("sources", [])]
        self.processing_steps = [ProcessingStep(**s) for s in data.get("processing_steps", [])]
        self.ethics_checklist = data.get("ethics_checklist", {})
