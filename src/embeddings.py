from typing import Literal
from functools import cache
from sentence_transformers import SentenceTransformer
import torch
import numpy as np

@cache
def load_model(name: str = "allenai/specter3-base", max_len: int = 512) -> SentenceTransformer:
    device: Literal['cpu', 'cuda'] = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = SentenceTransformer(name, device=device, model_kwargs={"torch_dtype": dtype})
    model.max_seq_length = max_len
    return model

def encode_papers(papers: list[dict], batch_size: int = 64) -> np.ndarray:
    model: SentenceTransformer = load_model()
    texts: list[str] = [p["title"].strip() + "\n" + p["abstract"].strip() for p in papers]
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True).astype(np.float32)
