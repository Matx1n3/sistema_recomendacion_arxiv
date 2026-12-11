from numpy import ndarray
import json
import faiss
import fastparquet as fp
import pandas as pd
from tqdm import tqdm

from src.utils import load_config
from src.embeddings import encode_papers

if __name__ == "__main__":
    
    config: dict = load_config()
    index: faiss.IndexFlatIP = faiss.IndexFlatIP(config["preprocessing"]["embedding_dim"])
    cols = config["data"]["columns"]
    meta_path = config["data"]["meta_path"]
    first = True
    max_papers = config["preprocessing"]["max_papers"]

    try:
        with open(config["data"]["raw_data_path"], encoding="utf-8") as raw_data_file:
            batch: list[dict] = []
            for line in tqdm(raw_data_file, desc="Papers", unit="paper", total=max_papers or 3_283_256):
                batch.append(json.loads(line))
                if len(batch) == config["preprocessing"]["batch_size_cpu"]:
                    batch_encodings: ndarray = encode_papers(batch, batch_size=config["preprocessing"]["batch_size_gpu"])

                    index.add(batch_encodings)

                    df = pd.DataFrame([{c: p.get(c) for c in cols} for p in batch]).astype("string")
                    fp.write(meta_path, df, append=not first)
                    first = False

                    batch = []
                    if (max_papers and index.ntotal > max_papers): break
            if batch:
                batch_encodings: ndarray = encode_papers(batch, batch_size=config["preprocessing"]["batch_size_gpu"])

                index.add(batch_encodings)

                df = pd.DataFrame([{c: p.get(c) for c in cols} for p in batch]).astype("string")
                fp.write(meta_path, df, append=not first)
                first = False

    except FileNotFoundError as e:
        raise FileNotFoundError(f"Check data.raw_data_path in config.yaml. {config["data"]["raw_data_path"]} not found") from e

    faiss.write_index(index, config["data"]["index_path"])