"""
Même conversion que conversion_docling_cli.py, mais avec l'API Python de Docling
au lieu de la ligne de commande. Plus rapide, parce que les modèles de Docling
ne sont chargés qu'une seule fois au lieu d'une fois par fichier.

C'est ce script qui a produit le dossier data/markdown/ utilisé à l'étape 5.
"""

import argparse
from pathlib import Path

from docling.document_converter import DocumentConverter

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "documents"
DEFAULT_OUTPUT = ROOT / "data" / "markdown"


def convert_folder(input_dir, output_dir):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    converter = DocumentConverter()

    # rglob parcourt aussi les sous dossiers. Il renvoie les dossiers eux mêmes,
    # d'où le is_file() pour ne pas les envoyer à Docling.
    for file_path in sorted(input_dir.rglob("*")):
        if not file_path.is_file():
            continue

        try:
            result = converter.convert(file_path)
        except Exception as e:
            # certains formats ne passent pas selon la version de Docling (audio, webp...)
            print(f"Ignoré : {file_path.name} ({e})")
            continue

        markdown = result.document.export_to_markdown()

        #je conserve la structure des sous dossiers
        relative_path = file_path.relative_to(input_dir).with_suffix(".md")
        output_file = output_dir / relative_path
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(markdown, encoding="utf-8")

        print(f"Converti : {file_path} -> {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Conversion du corpus en Markdown avec l'API Docling")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    convert_folder(args.input, args.output)
