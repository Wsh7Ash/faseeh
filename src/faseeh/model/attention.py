"""
Optimized Attention Mechanisms for Faseeh
Includes Flash Attention and memory-efficient implementations.
"""

import math
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False
    warnings.warn("Flash Attention not installed. Using standard attention.")


def apply_rotary_pos_emb_torch(q, k, cos, sin):
    """Apply rotary position embedding using PyTorch operations."""
    cos = cos[:, :, :q.shape[-2], :].unsqueeze(2)
    sin = sin[:, :, :q.shape[-2], :].unsqueeze(2)
    q_embed = (q * cos) + (rotate_half_torch(q) * sin)
    k_embed = (k * cos) + (rotate_half_torch(k) * sin)
    return q_embed, k_embed


def rotate_half_torch(x):
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class FaseehFlashAttention2(nn.Module):
    """Flash Attention 2 implementation for Faseeh model."""
    
    def __init__(self, config, layer_idx: Optional[int] = None):
        super().__init__()
        if not FLASH_ATTN_AVAILABLE:
            raise ImportError("Flash Attention is not available. Please install flash-attn.")
        
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            print(f"Warning: Instantiating {self.__class__.__name__} without passing layer_idx is not recommended.")
        
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        
        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(f"hidden_size must be divisible by num_heads")
        
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)
        
        self.rotary_emb = FaseehRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=self.rope_theta,
        )
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()
        
        # Project to Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        
        # Apply rotary position embedding
        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb_torch(query_states, key_states, cos, sin)
        
        # Handle past key values for generation
        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        
        past_key_value = (key_states, value_states) if use_cache else None
        
        # Repeat key/value heads for GQA/MQA if needed
        if self.num_key_value_groups > 1:
            key_states = key_states[:, :, :, None, :].expand(
                bsz, self.num_key_value_heads, q_len, self.num_key_value_groups, self.head_dim
            ).reshape(bsz, self.num_key_value_heads * self.num_key_value_groups, q_len, self.head_dim)
            value_states = value_states[:, :, :, None, :].expand(
                bsz, self.num_key_value_heads, q_len, self.num_key_value_groups, self.head_dim
            ).reshape(bsz, self.num_key_value_heads * self.num_key_value_groups, q_len, self.head_dim)
        
        # Use Flash Attention
        try:
            attn_output = flash_attn_func(
                query_states, key_states, value_states,
                dropout_p=0.0 if not self.training else 0.0,
                softmax_scale=None,
                causal=self.is_causal,
            )
        except Exception as e:
            # Fallback to standard attention if Flash Attention fails
            warnings.warn(f"Flash Attention failed: {e}. Falling back to standard attention.")
            attn_output = self._standard_attention(
                query_states, key_states, value_states, attention_mask, q_len
            )
        
        # Reshape output
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_proj(attn_output)
        
        if not output_attentions:
            attn_weights = None
        
        return attn_output, attn_weights, past_key_value
    
    def _standard_attention(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        q_len: int,
    ) -> torch.Tensor:
        """Standard attention implementation as fallback."""
        bsz, num_heads, q_len, head_dim = query_states.shape
        _, _, kv_len, _ = key_states.shape
        
        # Compute attention scores
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(head_dim)
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        # Softmax
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, value_states)
        
        return attn_output


class FaseehAttentionWrapper(nn.Module):
    """Wrapper to select between Flash Attention and standard attention."""
    
    def __init__(self, config, layer_idx: Optional[int] = None, use_flash_attention: bool = True):
        super().__init__()
        self.use_flash_attention = use_flash_attention and FLASH_ATTN_AVAILABLE
        
        if self.use_flash_attention:
            self.attention = FaseehFlashAttention2(config, layer_idx)
        else:
            # Use standard attention from modeling_faseeh
            from .modeling_faseeh import FaseehAttention
            self.attention = FaseehAttention(config, layer_idx)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        return self.attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )


if __name__ == "__main__":
    # Test if Flash Attention is available
    if FLASH_ATTN_AVAILABLE:
        print("Flash Attention is available!")
    else:
        print("Flash Attention is not available. Install with: pip install flash-attn")
