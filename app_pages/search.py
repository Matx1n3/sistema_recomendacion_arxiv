import pandas as pd
import streamlit as st

from src.components import render_card
from src.engine import search_papers

st.caption("Búsqueda semántica sobre el índice de arXiv")


@st.cache_data(max_entries=64)
def _search(query: str, k: int) -> pd.DataFrame:
    return search_papers(query, k)


with st.container(horizontal=True, vertical_alignment="bottom"):
    query = st.text_input(
        "Consulta",
        key="q",
        type="search",
        icon=":material/search:",
        placeholder="p. ej. graph neural networks for recommendation",
        bind="query-params",
    )
    k = st.select_slider("Resultados", options=[5, 10, 20, 30, 50], value=10, key="k", width=220)

query = (query or "").strip()
if not query:
    st.caption("Escribe una consulta y pulsa Enter para buscar en el índice.")
else:
    with st.spinner("Buscando..."):
        results = _search(query, k)

    if results.empty:
        st.info("No se han encontrado papers para esa consulta.", icon=":material/search_off:")
    else:
        st.caption(f"{len(results)} resultados para «{query}»")
        for _, row in results.iterrows():
            render_card(row, context="search")
