import pytest

from tests.fakes import FakeMistral
from utils.query_classifier import QueryClassifier


@pytest.fixture
def classifier():
    # le faux client répond DIRECT : si un test passe par le LLM, on le verra
    return QueryClassifier(client=FakeMistral(chat_answer="DIRECT : question générale"))


@pytest.mark.parametrize("question", ["Bonjour", "merci !", "Au revoir", "qui es-tu ?"])
def test_salutations_sans_rag(classifier, question):
    needs_rag, confidence, _ = classifier.needs_rag(question)
    assert needs_rag is False
    assert confidence > 0.9


@pytest.mark.parametrize("question", [
    "Quels sont les horaires de la mairie ?",
    "Combien coûte le projet de rénovation de la voirie ?",
    "Quand a lieu le marché de Noël ?",
])
def test_mots_cles_commune(classifier, question):
    needs_rag, _, reason = classifier.needs_rag(question)
    assert needs_rag is True
    assert "Mots clés" in reason


def test_pas_de_faux_positif_sur_un_morceau_de_mot(classifier):
    # "bus" ne doit pas être détecté dans "abus" : la question part donc vers le LLM
    needs_rag, _, reason = classifier.needs_rag("Parle moi des abus de langage")
    assert needs_rag is False
    assert reason == "question générale"


def test_cas_ambigu_tranche_par_le_llm():
    clf = QueryClassifier(client=FakeMistral(chat_answer="RAG : demande un nom propre à la commune"))
    needs_rag, confidence, reason = clf.needs_rag("Qui a gagné le concours de pétanque ?")
    assert needs_rag is True
    assert confidence == 0.85
    assert reason == "demande un nom propre à la commune"


def test_reponse_llm_illisible_donne_rag_par_precaution():
    clf = QueryClassifier(client=FakeMistral(chat_answer="je ne sais pas"))
    needs_rag, confidence, _ = clf.needs_rag("Une question bizarre")
    assert needs_rag is True
    assert confidence == 0.6
