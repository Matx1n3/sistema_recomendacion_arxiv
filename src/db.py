from functools import cache
import faiss
import pandas as pd
import json
from pathlib import Path

from src.utils import load_config

@cache
def load_index() -> faiss.Index:
    config = load_config()
    index = faiss.read_index(config["data"]["index_path"], faiss.IO_FLAG_READ_ONLY)
    index.nprobe = config["search"]["nprobe"]
    index.make_direct_map()
    return index

@cache
def load_meta() -> pd.DataFrame:
    return pd.read_parquet(load_config()["data"]["meta_path"])

@cache
def load_id_to_pos() -> dict[str, int]:
    meta = load_meta()
    return {paper_id: pos for pos, paper_id in enumerate(meta["id"])}

@cache
def load_ratings() -> dict[str, int]:
    config = load_config()
    try:
        return json.loads(Path(config["data"]["ratings_path"]).read_text())
    except FileNotFoundError:
        return {}


def save_rating(arxiv_id: str, rating: int) -> None:
    ratings = load_ratings()
    ratings[arxiv_id] = rating
    Path(load_config()["data"]["ratings_path"]).write_text(json.dumps(ratings, indent=2))