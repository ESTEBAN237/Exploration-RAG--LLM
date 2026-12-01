"""
OCR d'une image avec l'API Mistral (mistral-ocr-latest).

On envoie l'image encodée en base64 et l'API renvoie directement du Markdown.
La clé API est lue dans la variable d'environnement MISTRAL_API_KEY dans mon fichier .env
"""

import base64
import mimetypes
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from mistralai.client import Mistral

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"
DEFAULT_IMAGE = DATA_DIR / "evenements" / "marche_noel_trifouillis_2023.png"


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def main(image_path):
    load_dotenv()
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])

    mime_type = mimetypes.guess_type(str(image_path))[0] or "image/png"
    base64_image = encode_image(image_path)

    ocr_response = client.ocr.process(
        model="mistral-ocr-latest",
        document={
            "type": "image_url",
            "image_url": f"data:{mime_type};base64,{base64_image}",
        },
    )

    # une image = une page, mais on boucle quand même au cas où on passe un PDF plus tard
    for page in ocr_response.pages:
        print(page.markdown)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE)
