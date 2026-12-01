"""
Extraction d'un PDF avec PyMuPDF4LLM.

Cette lib est pensée pour préparer des documents pour un LLM : elle sort du Markdown
avec les titres, les listes et les tableaux.
"""

import sys
from pathlib import Path

import pymupdf4llm

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"
DEFAULT_PDF = DATA_DIR / "communication" / "Acceuil_affichage_Mairie de Triffouillis sur Loire.pdf"


if __name__ == "__main__":
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PDF

    md_text = pymupdf4llm.to_markdown(str(pdf_path))
    print("=== Contenu Markdown extrait avec PyMuPDF4LLM ===")
    print(md_text)
