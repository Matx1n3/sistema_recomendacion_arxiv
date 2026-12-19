import pandas as pd
import streamlit as st

from src.db import load_ratings, save_rating
from src.engine import get_similar_papers

MAX_AUTHORS_CHARS = 180


def _clean(text: object) -> str:
    """Collapse arXiv's hard line breaks and repeated spaces."""
    return " ".join(str(text).split())


def _paper_url(row: pd.Series) -> str:
    doi = row.get("doi")
    if isinstance(doi, str) and doi.strip():
        return f"https://doi.org/{doi.strip()}"
    return f"https://arxiv.org/abs/{row['id']}"


@st.cache_data(max_entries=256)
def _similar(arxiv_id: str, k: int) -> pd.DataFrame:
    return get_similar_papers(arxiv_id, k)


def _on_rate(pid: str, key: str) -> None:
    val = st.session_state.get(key)
    if val is None:
        return
    stars = val + 1
    if load_ratings().get(pid) != stars:
        save_rating(pid, stars)
        st.toast(f"Valoración guardada: {stars} ★", icon=":material/check_circle:")


def render_card(row: pd.Series, context: str, allow_similar: bool = True) -> None:
    pid = str(row["id"])
    current = load_ratings().get(pid)
    url = _paper_url(row)

    with st.container(border=True, key=f"card_{context}_{pid}"):
        with st.container(horizontal=True, vertical_alignment="top"):
            st.markdown(f"**[{_clean(row['title'])}]({url})**", width="stretch")
            if "score" in row and pd.notna(row["score"]):
                st.badge(f"{row['score']:.2f}", color="blue", icon=":material/insights:", help="Similitud")
            elif "rating" in row and pd.notna(row["rating"]):
                st.badge(str(int(row["rating"])), color="orange", icon=":material/star:")

        authors = _clean(row["authors"])
        if len(authors) > MAX_AUTHORS_CHARS:
            authors = authors[:MAX_AUTHORS_CHARS].rsplit(",", 1)[0] + " et al."
        st.caption(f"{authors} · arXiv:{pid}")

        with st.container(horizontal=True, gap="xsmall"):
            for cat in str(row["categories"]).split():
                st.badge(cat, color="gray")

        with st.expander("Abstract", icon=":material/description:"):
            st.write(_clean(row["abstract"]))

        with st.container(horizontal=True, vertical_alignment="center"):
            st.link_button("Abrir", url, icon=":material/open_in_new:", type="tertiary")
            fb_key = f"fb_{context}_{pid}"
            st.feedback(
                "stars",
                key=fb_key,
                default=(current - 1) if current else None,
                on_change=_on_rate,
                args=(pid, fb_key),
            )
            if allow_similar:
                st.space("stretch")
                st.toggle("Similares", key=f"show_sim_{context}_{pid}")

        if allow_similar and st.session_state.get(f"show_sim_{context}_{pid}"):
            with st.container(border=True):
                st.caption("Papers similares")
                with st.spinner("Buscando papers similares..."):
                    similar = _similar(pid, 5)
                for _, srow in similar.iterrows():
                    render_card(srow, context=f"{context}_sim_{pid}", allow_similar=False)
