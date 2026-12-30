"""Repère les noms de fichiers aux accents cassés (« RÃˆGLEMENT » au lieu de « RÈGLEMENT »)."""

from pathlib import Path

DONNEES = Path(__file__).resolve().parent.parent / "data"


def repare(nom):
    # le texte UTF-8 a été relu comme du Windows-1252 : on fait le chemin inverse.
    # Un nom déjà correct provoque une erreur de décodage et reste tel quel.
    try:
        return nom.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return nom


total = 0
for chemin in DONNEES.rglob("*"):
    nouveau = repare(chemin.name)
    if nouveau != chemin.name:
        total += 1
        print(f"{chemin.name}\n  -> {nouveau}")

print(f"\n{total} fichiers avec des accents cassés.")