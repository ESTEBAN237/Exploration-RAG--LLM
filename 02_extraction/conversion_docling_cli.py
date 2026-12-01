"""
Exercice de la partie 1 : convertir tout le corpus de la mairie en Markdown
en appelant la commande docling depuis Python.

"""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "documents"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "markdown_outputs"


def convert_documents_to_markdown(input_dir, output_dir):

    if not os.path.isdir(input_dir):
        print(f"Erreur : le répertoire '{input_dir}' n'existe pas.")
        return

    os.makedirs(output_dir, exist_ok=True)

    print(f"Début de la conversion des documents de '{input_dir}'")
    print(f"vers '{output_dir}'...\n")

    # os.walk descend dans tous les sous dossiers
    for root, dirs, files in os.walk(input_dir):

        for filename in files:

            input_path = os.path.join(root, filename)

            # on recrée le même sous dossier côté sortie
            relative_dir = os.path.relpath(root, input_dir)
            if relative_dir == ".":
                current_output_dir = output_dir
            else:
                current_output_dir = os.path.join(output_dir, relative_dir)

            os.makedirs(current_output_dir, exist_ok=True)

            print(f"Traitement de : {input_path}")

            cmd = [
                "docling",
                input_path,
                "--to", "md",
                "--output", current_output_dir,
            ]

            try:
                subprocess.run(
                    cmd,
                    check=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                print(f"✓ Conversion réussie : {filename}")

            except subprocess.CalledProcessError as e:
                print(f"✗ Erreur lors de la conversion de : {filename}")
                print(e.stderr)

            except FileNotFoundError:
                print("✗ La commande 'docling' n'a pas été trouvée.")
                print("Installe Docling avec :")
                print("python -m pip install docling")
                return

    print("\nConversion terminée.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Conversion du corpus en Markdown avec la CLI Docling")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="dossier des documents sources")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="dossier de sortie des .md")
    args = parser.parse_args()

    convert_documents_to_markdown(args.input, args.output)
