"""
Extraction du texte d'un PDF avec PyPDF2.

C'est la méthode la plus simple : on lit page par page et on récupère le texte brut.
Pas de mise en forme, les tableaux et les titres sont aplatis.
"""

import sys
from pathlib import Path

import PyPDF2

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"
DEFAULT_PDF = DATA_DIR / "communication" / "Acceuil_affichage_Mairie de Triffouillis sur Loire.pdf"


def extract_text(pdf_path):
    text = ""
    # le fichier doit être ouvert en binaire
    with open(pdf_path, "rb") as pdf_file:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text


if __name__ == "__main__":
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PDF
    print(extract_text(pdf_path))
