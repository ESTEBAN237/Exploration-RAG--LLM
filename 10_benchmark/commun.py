"""Outils partagés par les scripts du banc d'essai."""

import re
import unicodedata


# ---------------------------------------------------------------- comparer des textes

def normaliser(texte):
    """Minuscules, sans accents, « 750 000 » devient « 750000 », « 8 h 30 » devient « 8h30 »."""
    texte = unicodedata.normalize("NFKD", texte)
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    texte = texte.lower().replace("’", "'").replace("*", "")
    texte = re.sub(r"\s+", " ", texte)
    # « 3 750 000 » ou « 3.750.000 » en un seul nombre (mais pas « m2 150 »)
    texte = re.sub(r"(?<![a-z\d])\d{1,3}(?:[ .]\d{3})+(?!\d)", lambda m: re.sub(r"[ .]", "", m.group()), texte)
    texte = re.sub(r"(\d) ?h ?(?=\d)", r"\1h", texte)
    texte = re.sub(r"(\d) h\b", r"\1h", texte)
    return texte


def contient(texte_normalise, motif):
    """Cherche le motif sans confondre « 1h30 » avec « 11h30 »."""
    motif = normaliser(motif)
    avant = r"(?<!\d)" if motif[0].isdigit() else ""
    apres = r"(?!\d)" if motif[-1].isdigit() else ""
    return re.search(avant + re.escape(motif) + apres, texte_normalise) is not None


def part_des_mots_cles(groupes, texte):
    """Part des éléments attendus présents dans le texte (0 à 1).

    groupes est une liste d'éléments attendus, chacun avec ses écritures possibles.
    """
    texte = normaliser(texte)
    trouves = sum(any(contient(texte, m) for m in ecritures) for ecritures in groupes)
    return trouves / len(groupes)