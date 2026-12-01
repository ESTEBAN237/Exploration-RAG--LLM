"""
OCR d'une image avec EasyOCR.

Le modèle est téléchargé au premier lancement. Ça tourne sur CPU mais c'est lent,
avec un GPU c'est beaucoup plus rapide.
"""

import sys
from pathlib import Path

import easyocr

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"
DEFAULT_IMAGE = DATA_DIR / "evenements" / "marche_noel_trifouillis_2023.png"


def ocr_image(image_path, langues=("fr",)):
    # on peut ajouter d'autres langues dans la liste
    reader = easyocr.Reader(list(langues))
    results = reader.readtext(str(image_path))

    # chaque résultat contient la boîte englobante, le texte et un score de confiance.
    # ici je ne garde que le texte
    full_text = ""
    for bbox, text, prob in results:
        full_text += text + "\n"
    return full_text


if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE
    print(ocr_image(image_path))
