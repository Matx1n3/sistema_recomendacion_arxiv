from numpy import ndarray
import json
import faiss
import fastparquet as fp
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils import load_config
from src.embeddings import encode_papers


def main() -> None:
    config: dict = load_config()
    flat_index: faiss.IndexFlatIP = faiss.IndexFlatIP(config["preprocessing"]["embedding_dim"])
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

                    flat_index.add(batch_encodings)

                    df = pd.DataFrame([{c: p.get(c) for c in cols} for p in batch]).astype("string")
                    fp.write(meta_path, df, append=not first)
                    first = False

                    batch = []
                    if (max_papers and flat_index.ntotal > max_papers): break
            if batch:
                batch_encodings: ndarray = encode_papers(batch, batch_size=config["preprocessing"]["batch_size_gpu"])

                flat_index.add(batch_encodings)

                df = pd.DataFrame([{c: p.get(c) for c in cols} for p in batch]).astype("string")
                fp.write(meta_path, df, append=not first)
                first = False

    except FileNotFoundError as e:
        raise FileNotFoundError(f"Check data.raw_data_path in config.yaml. {config["data"]["raw_data_path"]} not found") from e

    _write_quantized_index(flat_index, config)


def _write_quantized_index(flat_index: faiss.IndexFlatIP, config: dict) -> None:
    """Train an IVF+SQ8 index from the in-memory flat index and write it to disk.

    The flat index built above is exact but ~4x the size of its SQ8-quantized
    equivalent and brute-force at search time (see OOM_CRASH_INVESTIGATION.md).
    This is the index the app actually loads (config.data.index_path).
    """
    d = flat_index.d
    ntotal = flat_index.ntotal
    nlist = config["preprocessing"]["nlist"]
    train_size = min(config["preprocessing"]["train_size"], ntotal)

    rng = np.random.default_rng(42)
    train_ids = np.sort(rng.choice(ntotal, size=train_size, replace=False))
    train_vectors = np.stack([flat_index.reconstruct(int(i)) for i in train_ids]).astype(np.float32)

    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFScalarQuantizer(quantizer, d, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    print("Training IVF+SQ8 quantizer...")
    index.train(train_vectors)
    del train_vectors

    batch_size = 100_000
    for start in tqdm(range(0, ntotal, batch_size), desc="Quantizing", unit="batch"):
        end = min(start + batch_size, ntotal)
        index.add(flat_index.reconstruct_n(start, end - start))

    faiss.write_index(index, config["data"]["index_path"])


if __name__ == "__main__":
    main()
