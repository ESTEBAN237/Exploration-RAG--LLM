from tests.fakes import FakeMistral
from utils.query_classifier import QueryClassifier
from utils.rag_pipeline import answer_question


class StoreQuiCompte:
    """Faux vector store qui note s'il a été interrogé."""

    def __init__(self, results):
        self.results = results
        self.called = False

    def search(self, query, k=5, min_score=None):
        self.called = True
        return self.results


RESULTAT = [{"text": "La mairie ouvre à 8h30.", "metadata": {"source": "infos.pdf"}, "score": 88.0}]


def test_mode_direct_sans_recherche():
    client = FakeMistral(chat_answer="Bonjour !")
    store = StoreQuiCompte(RESULTAT)

    result = answer_question("Bonjour", store, QueryClassifier(client=client), client, "test")

    assert store.called is False
    assert result["metadata"]["mode"] == "DIRECT"
    assert result["sources"] == []


def test_mode_rag_injecte_le_contexte():
    client = FakeMistral(chat_answer="La mairie ouvre à 8h30.")
    store = StoreQuiCompte(RESULTAT)

    result = answer_question("Horaires de la mairie ?", store, QueryClassifier(client=client), client, "test")

    assert store.called is True
    assert result["metadata"]["mode"] == "RAG"
    system_prompt = client.chat.last_messages[0]["content"]
    assert "La mairie ouvre à 8h30." in system_prompt
    assert "infos.pdf" in system_prompt


def test_mode_rag_sans_resultat():
    client = FakeMistral(chat_answer="Je n'ai pas trouvé.")
    store = StoreQuiCompte([])

    result = answer_question("Budget de la mairie ?", store, QueryClassifier(client=client), client, "test")

    assert result["sources"] == []
    assert "aucune information pertinente" in client.chat.last_messages[0]["content"]
