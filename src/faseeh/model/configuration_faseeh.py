"""
Faseeh Model Configuration
Configuration class for the Faseeh transformer model.
"""

from typing import Optional, Dict
import json


class FaseehConfig:
    """Configuration class for Faseeh model."""
    
    model_type = "faseeh"
    
    def __init__(
        self,
        vocab_size: int = 65536,
        hidden_size: int = 4096,
        intermediate_size: int = 11008,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: Optional[int] = None,
        hidden_act: str = "silu",
        max_position_embeddings: int = 4096,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 2,
        eos_token_id: int = 3,
        pretraining_tp: int = 1,
        tie_word_embeddings: bool = False,
        rope_theta: float = 10000.0,
        rope_scaling: Optional[Dict] = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        mlp_bias: bool = False,
        head_dim: Optional[int] = None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        
        # For MQA/GQA
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        
        self.pretraining_tp = pretraining_tp
        self.tie_word_embeddings = tie_word_embeddings
        
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.mlp_bias = mlp_bias
        self.head_dim = head_dim
        
        # Additional attributes
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        """Load configuration from a pretrained model."""
        config_file = pretrained_model_name_or_path
        if not config_file.endswith('.json'):
            config_file = f"{pretrained_model_name_or_path}/config.json"
        
        with open(config_file, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        # Update with kwargs
        config_dict.update(kwargs)
        
        return cls(**config_dict)
    
    def save_pretrained(self, save_directory: str):
        """Save configuration to a directory."""
        import os
        os.makedirs(save_directory, exist_ok=True)
        
        config_dict = self.__dict__.copy()
        # Remove internal attributes if any
        config_dict = {k: v for k, v in config_dict.items() 
                      if not k.startswith('_') or k in ['model_type']}
        
        config_file = os.path.join(save_directory, 'config.json')
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    # Example usage
    config = FaseehConfig(
        vocab_size=65536,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
    )
    print(f"FaseehConfig: {config.__dict__}")
