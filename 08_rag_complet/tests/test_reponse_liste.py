"""Mistral Large renvoie une liste de blocs : on vérifie qu'on n'en garde que le texte."""

from types import SimpleNamespace

from tests.fakes import FakeMistral
from utils.rag_pipeline import answer_question, texte_de

BLOCS = [
    SimpleNamespace(type="thinking", thinking=[SimpleNamespace(type="text", text="Je réfléchis...")]),
    SimpleNamespace(type="text", text="La mairie ouvre à 8h30."),
]


def test_une_chaine_reste_identique():
    assert texte_de("Bonjour") == "Bonjour"


def test_on_ignore_la_reflexion():
    assert texte_de(BLOCS) == "La mairie ouvre à 8h30."


def test_contenu_vide():
    assert texte_de(None) == ""


def test_le_pipeline_renvoie_du_texte():
    client = FakeMistral(chat_answer=BLOCS)
    classifieur = SimpleNamespace(needs_rag=lambda question: (False, 1.0, "test"))

    resultat = answer_question("Bonjour", None, classifieur, client, "mistral-large-latest")

    assert resultat["answer"] == "La mairie ouvre à 8h30."