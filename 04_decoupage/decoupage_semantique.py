"""
Exercice de la partie 1 : découpage "sémantique" avec spaCy.

spaCy détecte les frontières de phrases, et on regroupe les phrases entières tant
qu'on ne dépasse pas la taille max. Résultat : on ne coupe jamais une phrase en deux,
contrairement au découpage par caractères.

Avant de lancer : python -m spacy download fr_core_news_sm
"""

import sys
from pathlib import Path

import spacy

MARKDOWN_DIR = Path(__file__).resolve().parent.parent / "data" / "markdown"
DEFAULT_FILE = MARKDOWN_DIR / "instances" / "RÈGLEMENT MUNICIPAL.md"

nlp = spacy.load("fr_core_news_sm")


def semantic_chunking(text, max_chunk_size=1500):
    doc = nlp(text)
    chunks = []
    current_chunk = []

    for sent in doc.sents:
        # on teste la taille qu'aurait le chunk si on lui ajoutait cette phrase
        if len(" ".join(current_chunk + [sent.text])) <= max_chunk_size:
            current_chunk.append(sent.text)
        else:
            # le chunk courant est plein, on le ferme et on en démarre un nouveau.
            # le if évite d'ajouter un chunk vide quand une phrase seule dépasse la limite
            if current_chunk:
                chunks.append(" ".join(current_chunk))
            current_chunk = [sent.text]

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FILE
    text = path.read_text(encoding="utf-8")

    chunks = semantic_chunking(text)
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i + 1} ({len(chunk)} caractères):\n{chunk}\n")

    print(f"{len(chunks)} chunks au total.")
