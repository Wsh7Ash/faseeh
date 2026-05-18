""" 
Faseeh API Server
FastAPI-based inference API for serving Faseeh models.
"""

from typing import List, Optional, Dict, Any
import time
import json
import os

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..model.modeling_faseeh import FaseehForCausalLM
from ..tokenizer import FaseehTokenizer


# Pydantic models
class ChatMessage(BaseModel):
    role: str = Field(..., description="Message role: user, assistant, or system")
    content: str = Field(..., description="Message content")


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="faseeh-chat-7b")
    messages: List[ChatMessage]
    max_tokens: Optional[int] = Field(default=256, ge=1, le=4096)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.9, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(default=50, ge=1, le=500)
    stream: Optional[bool] = Field(default=False)


class CompletionRequest(BaseModel):
    prompt: str = Field(..., description="Input prompt")
    max_tokens: Optional[int] = Field(default=256)
    temperature: Optional[float] = Field(default=0.7)
    top_p: Optional[float] = Field(default=0.9)
    top_k: Optional[int] = Field(default=50)
    stream: Optional[bool] = Field(default=False)


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "Wsh7Ash"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: List[Dict[str, Any]]


def create_app(
    model_path: str,
    tokenizer_path: str,
    device: Optional[str] = None,
    max_model_len: int = 4096,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model and tokenizer
    tokenizer = FaseehTokenizer.from_pretrained(tokenizer_path)
    model = FaseehForCausalLM.from_pretrained(model_path)
    model.to(device)
    model.eval()

    app = FastAPI(
        title="Faseeh API",
        description="Open-source Arabic LLM API",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/v1/models", response_model=ModelListResponse)
    async def list_models():
        return ModelListResponse(
            data=[{"id": "faseeh-chat-7b", "object": "model", "created": int(time.time()), "owned_by": "Wsh7Ash"}]
        )

    @app.get("/v1/models/{model_id}", response_model=ModelInfo)
    async def get_model_info(model_id: str):
        return ModelInfo(id=model_id, created=int(time.time()))

    @app.post("/v1/chat/completions")
    async def chat_completion(request: ChatCompletionRequest):
        format_messages = []
        for msg in request.messages:
            if msg.role == "system":
                format_messages.append(f"<|system|>{msg.content}<|end|>")
            elif msg.role == "user":
                format_messages.append(f"<|user|>{msg.content}<|end|>")
            elif msg.role == "assistant":
                format_messages.append(f"<|assistant|>{msg.content}<|end|>")
        format_messages.append("<|assistant|>")
        prompt = "".join(format_messages)

        input_ids = tokenizer.encode(prompt, add_special_tokens=True, return_tensors='pt').to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                do_sample=True,
                pad_token_id=tokenizer.special_tokens.get('<pad>', 0),
            )
            generated = outputs[0, input_ids.shape[1]:]
            response_text = tokenizer.decode(generated, skip_special_tokens=True)

        return {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": response_text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": input_ids.shape[1], "completion_tokens": len(generated), "total_tokens": input_ids.shape[1] + len(generated)},
        }

    @app.post("/v1/completions")
    async def completion(request: CompletionRequest):
        input_ids = tokenizer.encode(request.prompt, add_special_tokens=True, return_tensors='pt').to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                do_sample=True,
                pad_token_id=tokenizer.special_tokens.get('<pad>', 0),
            )
            generated = outputs[0, input_ids.shape[1]:]
            response_text = tokenizer.decode(generated, skip_special_tokens=True)

        return {
            "id": f"cmpl-{int(time.time())}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": "faseeh-chat-7b",
            "choices": [{"index": 0, "text": response_text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": input_ids.shape[1], "completion_tokens": len(generated), "total_tokens": input_ids.shape[1] + len(generated)},
        }

    @app.get("/health")
    async def health():
        return {"status": "healthy", "model": "faseeh-chat-7b", "device": device}

    return app


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Start Faseeh API server")
    parser.add_argument("--model", required=True, help="Path to model")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer")
    parser.add_argument("--host", default="0.0.0.0", help="Host")
    parser.add_argument("--port", type=int, default=8000, help="Port")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    args = parser.parse_args()

    app = create_app(model_path=args.model, tokenizer_path=args.tokenizer)
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)


if __name__ == "__main__":
    main()
