import streamlit as st

from src.components import render_card
from src.db import load_meta, load_ratings

ratings = load_ratings()
if not ratings:
    st.info(
        "Valora papers desde Buscar o Para ti y aparecerán aquí.",
        title="Aún no has valorado ningún paper",
        icon=":material/star_outline:",
    )
else:
    meta = load_meta()
    rated_meta = meta[meta["id"].isin(ratings.keys())].copy()
    rated_meta["rating"] = rated_meta["id"].map(ratings)
    rated_meta = rated_meta.sort_values("rating", ascending=False)

    counts = rated_meta["rating"].value_counts()
    stars = st.pills(
        "Filtrar por estrellas",
        options=[5, 4, 3, 2, 1],
        selection_mode="multi",
        format_func=lambda s: f"{s} ★ ({counts.get(s, 0)})",
        key="rated_filter",
    )
    if stars:
        rated_meta = rated_meta[rated_meta["rating"].isin(stars)]

    st.caption(f"{len(rated_meta)} de {len(ratings)} papers valorados")
    for _, row in rated_meta.iterrows():
        render_card(row, context="rated", allow_similar=False)
