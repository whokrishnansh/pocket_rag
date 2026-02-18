from __future__ import annotations

import os
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
PROMO_INDEX_DIR = BASE_DIR / "promo_index"
COLLECTION_NAME = "success_promos"
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")


def load_vector_db() -> Chroma:
    """Load the local Chroma vector database."""
    if not PROMO_INDEX_DIR.exists() or not any(PROMO_INDEX_DIR.iterdir()):
        raise FileNotFoundError(
            "Vector index not found. Run `python build_index.py` first."
        )

    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
    )

    return Chroma(
        persist_directory=str(PROMO_INDEX_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


def _format_retrieved_promos(retrieved_docs: list) -> str:
    formatted = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        source = doc.metadata.get("source", f"promo_{idx}")
        formatted.append(f"संदर्भ प्रोमो {idx} ({source}):\n{doc.page_content}")
    return "\n\n".join(formatted)


def _is_devanagari_only(text: str) -> bool:
    return bool(DEVANAGARI_PATTERN.search(text)) and not bool(LATIN_PATTERN.search(text))


def generate_promo(episode_script: str) -> str:
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is missing. Set it in your environment and try again."
        )

    cleaned_script = episode_script.strip()
    if not cleaned_script:
        raise ValueError("Episode script is empty. Please provide valid episode text.")

    db = load_vector_db()
    docs = db.similarity_search(cleaned_script, k=3)
    context = "\n\n".join([d.page_content for d in docs])

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.9,
        max_tokens=1800
    )

    system_prompt = """
You are a top-performing PocketFM promo writer.
Your promos consistently achieve CPI below 15.

You must imitate the tone, pacing, emotional spikes,
and hook structure of the successful promos provided.

Never write generic promo language.
"""

    user_prompt = f"""
Successful promo references:
{context}

Write a high-intensity cinematic promo using the strongest
moments from the script below.

STRICT STRUCTURE:

1. Start with a powerful character dialogue.
2. Reveal tragedy or betrayal.
3. Emotional breaking point.
4. Hidden enemy or secret.
5. Escalating danger.
6. Curiosity-driven ending.

STRICT RULES:

- Length: 900–1200 words.
- Language: Hindi (Devanagari).
- Do not change character names.
- Avoid generic narration.
- No repetitive “क्या वो…” lines.
- Every 3–4 paragraphs must contain a twist.
- Do not narrate events sequentially like an episode.
- Compress the story into high-stakes emotional moments.
- Every major section must contain a life-changing threat,
  betrayal, or irreversible loss.
- You are allowed to intensify or exaggerate events
  to increase intrigue and emotional stakes.
- Replace planning scenes or slow scenes
  with emotional or dangerous moments.

Episode script:
{cleaned_script}
"""

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    promo = response.content

    # Hard length enforcement
    word_count = len(promo.split())

    if word_count < 900:
        continuation_prompt = f"""
Continue the following promo from where it stopped.

STRICT RULES:
- Stay in Hindi (Devanagari).
- Maintain same tone and intensity.
- Do not restart the story.
- Do not summarize.
- Continue directly from the last line.
- Ensure total length crosses 1000 words.

Existing promo:
{promo}
"""

        continuation = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": continuation_prompt},
        ])
        promo += "\n\n" + continuation.content

    return promo
