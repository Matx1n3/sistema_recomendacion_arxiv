import streamlit as st

from src.db import load_meta, load_ratings

st.set_page_config(page_title="arXiv recommender", page_icon=":material/menu_book:", layout="wide")

pg = st.navigation(
    [
        st.Page(
            "app_pages/search.py",
            title="Buscar",
            icon=":material/search:",
            default=True,
            help="Búsqueda semántica sobre el índice de arXiv a partir de una consulta en texto libre.",
        ),
        st.Page(
            "app_pages/recommendations.py",
            title="Para ti",
            icon=":material/auto_awesome:",
            help="Recomendaciones calculadas a partir de los papers que has valorado con 4 o 5 estrellas.",
        ),
        st.Page(
            "app_pages/rated.py",
            title="Mis valoraciones",
            icon=":material/star:",
            help="Lista de todos los papers que has valorado, de mejor a peor puntuados.",
        ),
    ]
)

st.title(pg.title, icon=pg.icon)

pg.run()

# Rendered after the page so the rated count reflects ratings saved during this run.
with st.sidebar:
    with st.container(horizontal=True):
        st.metric("Papers indexados", len(load_meta()), format="compact", border=True)
        st.metric("Valorados", len(load_ratings()), border=True)
