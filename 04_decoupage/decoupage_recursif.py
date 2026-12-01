"""
Découpage récursif avec chevauchement (LangChain).

Le splitter essaie de couper d'abord sur les paragraphes, puis les lignes, puis les
espaces, et ne coupe au milieu d'un mot qu'en dernier recours. Le chevauchement
répète la fin d'un segment au début du suivant pour ne pas perdre le contexte
pile à la frontière.

"""

import argparse
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

MARKDOWN_DIR = Path(__file__).resolve().parent.parent / "data" / "markdown"
DEFAULT_FILE = MARKDOWN_DIR / "instances" / "RÈGLEMENT MUNICIPAL.md"


def decouper(texte, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,        # taille max d'un segment, en caractères
        chunk_overlap=chunk_overlap,  # nombre de caractères repris du segment précédent
    )
    return text_splitter.split_text(texte)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=str(DEFAULT_FILE))
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    texte = Path(args.file).read_text(encoding="utf-8")
    segments = decouper(texte, args.size, args.overlap)

    for i, segment in enumerate(segments):
        print(f"Segment {i + 1} ({len(segment)} caractères):\n{segment}\n")

    print(f"{len(segments)} segments au total.")
