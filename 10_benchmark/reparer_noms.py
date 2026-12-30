"""Repère les noms de fichiers aux accents cassés (« RÃˆGLEMENT » au lieu de « RÈGLEMENT »)."""

import argparse
from pathlib import Path

DONNEES = Path(__file__).resolve().parent.parent / "data"


def repare(nom):
    # le texte UTF-8 a été relu comme du Windows-1252 : on fait le chemin inverse.
    # Un nom déjà correct provoque une erreur de décodage et reste tel quel.
    try:
        return nom.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return nom


parser = argparse.ArgumentParser(description="Répare les noms de fichiers aux accents cassés.")
parser.add_argument("--appliquer", action="store_true", help="renommer vraiment les fichiers")
args = parser.parse_args()

total = 0
# du plus profond au moins profond, pour renommer les fichiers avant leurs dossiers
for chemin in sorted(DONNEES.rglob("*"), key=lambda p: len(p.parts), reverse=True):
    nouveau = repare(chemin.name)
    if nouveau == chemin.name:
        continue
    cible = chemin.with_name(nouveau)
    if cible.exists():
        print(f"IGNORÉ (le fichier existe déjà) : {nouveau}")
        continue
    total += 1
    print(f"{chemin.name}\n  -> {nouveau}")
    if args.appliquer:
        chemin.rename(cible)

if args.appliquer:
    print(f"\n{total} fichiers renommés.")
else:
    print(f"\n{total} fichiers à renommer. Relance avec --appliquer pour le faire.")