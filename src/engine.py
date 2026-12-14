from itertools import zip_longest

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster

from src.embeddings import encode_query
from src.db import load_index, load_meta, load_id_to_pos, load_ratings


def _to_results(scores: np.ndarray, idx: np.ndarray, k: int, exclude: set[int] = frozenset()) -> pd.DataFrame:
    mask = (idx != -1) & ~np.isin(idx, list(exclude))
    results = load_meta().iloc[idx[mask]].copy()
    results["score"] = scores[mask]
    return results.head(k)


def search_papers(query: str, k: int) -> pd.DataFrame:
    scores, idx = load_index().search(x=encode_query(query), k=k)
    return _to_results(scores[0], idx[0], k)


def get_similar_papers(arxiv_id: str, k: int) -> pd.DataFrame:
    pos = load_id_to_pos()[arxiv_id]
    index = load_index()
    paper_embedding = index.reconstruct(pos).reshape(1, -1)

    scores, idx = index.search(x=paper_embedding, k=k + 1)
    return _to_results(scores[0], idx[0], k, exclude={pos})

def get_liked_papers(min_rating: int = 4) -> dict[str, int]:
    return {pid: r for pid, r in load_ratings().items() if r >= min_rating}

def _liked_embeddings(liked_papers: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    id_to_pos = load_id_to_pos()
    index = load_index()

    positions = [id_to_pos[pid] for pid in liked_papers]
    embeddings = np.stack([index.reconstruct(pos) for pos in positions])
    weights = np.array(list(liked_papers.values()), dtype=np.float32)
    return embeddings, weights


def prepare_profile_clustering(liked_papers: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    embeddings, weights = _liked_embeddings(liked_papers)
    Z = linkage(embeddings, method="average", metric="cosine") if len(embeddings) > 1 else np.empty((0, 4))
    return embeddings, weights, Z


def get_profiles(embeddings: np.ndarray, weights: np.ndarray, Z: np.ndarray, distance_threshold: float) -> np.ndarray:
    if len(embeddings) > 1:
        clusters = fcluster(Z, t=distance_threshold, criterion="distance")
    else:
        clusters = np.ones(len(embeddings), dtype=int)

    profiles = []
    for label in np.unique(clusters):
        mask = clusters == label
        profile = np.average(embeddings[mask], axis=0, weights=weights[mask])
        profile /= np.linalg.norm(profile)
        profiles.append(profile)
    return np.stack(profiles).astype(np.float32)


def get_recommendations(profiles: np.ndarray, k: int) -> pd.DataFrame:
    id_to_pos = load_id_to_pos()
    rated_positions = {id_to_pos[pid] for pid in load_ratings()}
    index = load_index()

    per_cluster = []
    for profile in profiles:
        scores, idx = index.search(x=profile.reshape(1, -1), k=k + len(rated_positions))
        per_cluster.append(_to_results(scores[0], idx[0], k, exclude=rated_positions))

    interleaved = (
        row
        for group in zip_longest(*(df.to_dict("records") for df in per_cluster))
        for row in group
        if row is not None
    )
    seen: set[str] = set()
    unique = []
    for row in interleaved:
        if row["id"] not in seen:
            seen.add(row["id"])
            unique.append(row)
        if len(unique) == k:
            break
    return pd.DataFrame(unique)