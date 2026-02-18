from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

from rag_core import generate_promo


def render_copy_button(text: str) -> None:
    """Render a browser-side copy button for generated promo text."""
    payload = json.dumps(text)
    components.html(
        f"""
        <div style=\"display:flex;align-items:center;gap:10px;\">
            <button
                onclick='navigator.clipboard.writeText({payload}).then(function(){{document.getElementById("copy-status").innerText="Copied";}}).catch(function(){{document.getElementById("copy-status").innerText="Copy failed";}});'
                style=\"padding:8px 14px;border-radius:8px;border:1px solid #999;cursor:pointer;background:#fff;\"
            >
                Copy to clipboard
            </button>
            <span id=\"copy-status\" style=\"font-size:14px;color:#444;\"></span>
        </div>
        """,
        height=60,
    )


st.set_page_config(page_title="PocketFM Promo Generator", layout="centered")
st.title("PocketFM Promo Generator")

if "generated_promo" not in st.session_state:
    st.session_state.generated_promo = ""

episode_script = st.text_area("Paste episode script", height=320)

if st.button("Generate Promo", type="primary"):
    if not episode_script.strip():
        st.warning("Please paste an episode script first.")
    else:
        with st.spinner("Generating promo..."):
            try:
                st.session_state.generated_promo = generate_promo(episode_script)
            except Exception as exc:
                st.error(str(exc))

st.text_area(
    "Generated Promo",
    value=st.session_state.generated_promo,
    height=220,
)

if st.session_state.generated_promo:
    render_copy_button(st.session_state.generated_promo)
