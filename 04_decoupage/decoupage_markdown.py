"""
Découpage basé sur la structure Markdown.

Comme Docling a converti les documents en Markdown, on peut s'appuyer sur les titres
pour couper. Chaque chunk correspond alors à une section logique du document, et le
titre est gardé dans les métadonnées, ce qui est très pratique pour citer la source.

Limite constatée sur le règlement municipal : Docling n'a pas reconnu tous les titres
d'articles (l'article 7 et tout ce qui suit l'article 10 se retrouvent fusionnés), donc
le dernier chunk fait plus de 7000 caractères. En pratique il faudrait repasser ces gros
chunks dans un découpage récursif derrière.
"""

import sys
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter

MARKDOWN_DIR = Path(__file__).resolve().parent.parent / "data" / "markdown"
DEFAULT_FILE = MARKDOWN_DIR / "instances" / "RÈGLEMENT MUNICIPAL.md"

# chaque tuple = (marqueur Markdown, nom de la clé dans les métadonnées)
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FILE
    texte = path.read_text(encoding="utf-8")

    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    md_header_splits = markdown_splitter.split_text(texte)

    # chaque élément est un Document LangChain : page_content + metadata
    for i, split in enumerate(md_header_splits):
        print(f"==== Chunk {i + 1} ====")
        print(f"Métadonnées : {split.metadata}")
        print(f"Contenu :\n{split.page_content}\n")

    print(f"{len(md_header_splits)} chunks au total.")
