import numpy as np
import pandas as pd
import streamlit as st

from src.components import render_card
from src.db import load_ratings
from src.engine import (
    get_liked_papers,
    get_profiles,
    get_recommendations,
    prepare_profile_clustering,
)

st.caption("Recomendaciones basadas en tus valoraciones")


@st.cache_data
def _prepare_profiles(liked_papers: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return prepare_profile_clustering(liked_papers)


@st.cache_data(max_entries=32)
def _recommend(profiles: np.ndarray, k: int, rated_ids: tuple[str, ...]) -> pd.DataFrame:
    # rated_ids is part of the cache key: rated papers are excluded from the results.
    return get_recommendations(profiles, k)


liked = get_liked_papers()
if not liked:
    st.info(
        "Valora algún paper con 4 o 5 estrellas desde Buscar o Mis valoraciones.",
        title="Todavía no hay recomendaciones",
        icon=":material/auto_awesome:",
    )
else:
    embeddings, weights, Z = _prepare_profiles(liked)

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="bottom", gap="large"):
            if len(embeddings) > 1:
                merge_distances = Z[:, 2]
                lo, hi = float(merge_distances.min()), float(merge_distances.max())
                if lo == hi:
                    hi = lo + 1e-3
                distance_threshold = st.slider(
                    "Diversidad de intereses",
                    min_value=lo,
                    max_value=hi,
                    value=float(np.median(merge_distances)),
                    format="%.2f",
                    key="distance_threshold",
                    help=(
                        "Valores bajos separan tus intereses en más perfiles distintos; "
                        "valores altos los agrupan en uno solo más general."
                    ),
                )
            else:
                distance_threshold = 0.0

            k = st.select_slider("Recomendaciones", options=[5, 10, 20, 30, 50], value=10, key="rec_k")

        profiles = get_profiles(embeddings, weights, Z, distance_threshold)
        n = len(profiles)
        st.caption(
            f":material/hub: {n} interés{'es' if n != 1 else ''} detectado{'s' if n != 1 else ''} "
            f"a partir de {len(liked)} paper{'s' if len(liked) != 1 else ''} bien valorado{'s' if len(liked) != 1 else ''}"
        )

    with st.spinner("Calculando recomendaciones..."):
        recs = _recommend(profiles, k, tuple(sorted(load_ratings())))

    if recs.empty:
        st.info("No hay más recomendaciones disponibles por ahora.", icon=":material/inbox:")
    else:
        for _, row in recs.iterrows():
            render_card(row, context="rec")
