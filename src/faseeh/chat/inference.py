"""
Faseeh Inference Module
Text generation, chat interface, and RLHF capabilities.
"""

import time
import json
from pathlib import Path
from typing import List, Optional, Union, Dict, Any
import torch
import torch.nn.functional as F
from transformers import GenerationConfig


class FaseehInference:
    def __init__(self, model, tokenizer, generation_config=None, device=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        if generation_config is None:
            self.generation_config = GenerationConfig(
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                top_k=50,
                do_sample=True,
            )
        else:
            self.generation_config = generation_config

    def generate(self, prompt: str, **kwargs) -> str:
        gen_kwargs = self.generation_config.to_dict()
        gen_kwargs.update(kwargs)
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=True, return_tensors='pt').to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(input_ids, **gen_kwargs)
        generated = outputs[0, input_ids.shape[1]:].tolist()
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def chat(self, messages: List[Dict[str, str]]) -> str:
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"<|system|>{content}<|end|>")
            elif role == "user":
                parts.append(f"<|user|>{content}<|end|>")
            elif role == "assistant":
                parts.append(f"<|assistant|>{content}<|end|>")
        parts.append("<|assistant|>")
        prompt = "".join(parts)
        return self.generate(prompt)

    def save(self, path: str):
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(save_path))
        self.tokenizer.save_pretrained(str(save_path))
        gen_config = {"generation_config": self.generation_config.to_dict()}
        with open(save_path / "inference_config.json", "w") as f:
            json.dump(gen_config, f, indent=2)

    @classmethod
    def load(cls, path: str, device=None):
        from ..model.modeling_faseeh import FaseehForCausalLM
        from ..tokenizer import FaseehTokenizer
        lp = Path(path)
        config_path = lp / "inference_config.json"
        gen_config = None
        if config_path.exists():
            with open(config_path) as f:
                gen_config_dict = json.load(f).get("generation_config", {})
                gen_config = GenerationConfig.from_dict(gen_config_dict)
        model = FaseehForCausalLM.from_pretrained(str(lp))
        tokenizer = FaseehTokenizer.from_pretrained(str(lp))
        return cls(model, tokenizer, generation_config=gen_config, device=device)
