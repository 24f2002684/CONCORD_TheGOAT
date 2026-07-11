import os
import logging
import torch
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from fastapi import HTTPException

logger = logging.getLogger("concord")

# Base directory represents the root of the backend folder: concord-backend/
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "qwen"

# Globals to store loaded model components once
_tokenizer = None
_model = None
_init_error = None

def initialize_model() -> None:
    """
    Loads the tokenizer and model once during FastAPI startup.
    Sets a global initialization error if anything fails, preventing startup crashes.
    """
    global _tokenizer, _model, _init_error
    
    logger.info(f"Initializing local Qwen model from path: {MODEL_PATH}")
    
    try:
        # Check if the folder exists
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Local model directory not found at: {MODEL_PATH.absolute()}. "
                f"Please ensure Qwen2.5-1.5B-Instruct files are placed in that folder."
            )
            
        start_time = time.time()
        
        # Load tokenizer
        logger.info("Loading Qwen tokenizer...")
        _tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH),
            use_fast=True,
            trust_remote_code=True
        )
        
        # Load model on CPU
        logger.info("Loading Qwen model on CPU (float32)...")
        _model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH),
            device_map="cpu",
            torch_dtype=torch.float32,
            trust_remote_code=True
        )
        
        duration = time.time() - start_time
        logger.info(f"Local Qwen model successfully initialized in {duration:.2f} seconds.")
        
    except Exception as e:
        _init_error = str(e)
        logger.error(f"Failed to load local Qwen model: {e}", exc_info=True)
        # We do not raise the exception here to ensure the FastAPI server can start up and serve
        # static content/explainers, while requests needing inference will receive HTTP 500.

def generate_response(
    messages: List[Dict[str, str]],
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 512,
    do_sample: bool = True
) -> str:
    """
    Executes model inference offline on CPU.
    Conforms to the system/user chat structure, decodes only newly generated tokens,
    and returns the raw output string.
    """
    global _tokenizer, _model, _init_error
    
    if _init_error:
        raise HTTPException(
            status_code=500,
            detail=f"Local LLM service failed to initialize on startup: {_init_error}"
        )
        
    if not _model or not _tokenizer:
        raise HTTPException(
            status_code=500,
            detail="Local LLM service is not initialized or loaded."
        )
        
    try:
        # 1. Format prompt with Qwen chat template
        prompt_text = _tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # 2. Tokenize prompt inputs
        inputs = _tokenizer([prompt_text], return_tensors="pt").to("cpu")
        input_length = inputs.input_ids.shape[1]
        
        # 3. Generate tokens with no-gradient tracking
        with torch.no_grad():
            output_ids = _model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=_tokenizer.eos_token_id
            )
            
        # 4. Extract only the newly generated tokens
        new_tokens = output_ids[0][input_length:]
        
        # 5. Decode response
        response = _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return response
        
    except Exception as e:
        logger.error(f"Offline model inference failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Offline inference error: {str(e)}"
        )
