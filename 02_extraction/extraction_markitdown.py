"""
Extraction d'un PDF avec MarkItDown.

Le résultat est du Markdown, ce qui garde un peu plus de structure que PyPDF2.
Installation : pip install "markitdown[pdf]"
"""

import sys
from pathlib import Path

from markitdown import MarkItDown

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"
DEFAULT_PDF = DATA_DIR / "communication" / "Acceuil_affichage_Mairie de Triffouillis sur Loire.pdf"


if __name__ == "__main__":
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PDF

    md = MarkItDown()
    result = md.convert(str(pdf_path))
    print(result.text_content)
