"""Tests de la couche base de données (exercice de la partie 2, chapitre 5).

 Ici je teste sur une vraie base SQLite temporaire: c'est plus simple à lire et ça vérifie
aussi que le modèle SQLAlchemy est correct.
"""

import datetime

from utils.database import get_all_interactions, log_interaction, update_feedback


def test_log_interaction_renvoie_un_id():
    interaction_id = log_interaction(
        query="Quels sont les horaires de la mairie ?",
        response="Du lundi au vendredi de 8h30 à 12h00.",
        sources=[{"text": "Horaires...", "metadata": {"source": "x.pdf"}, "score": 82.0}],
        metadata={"mode": "RAG", "confidence": 0.9, "reason": "mots clés"},
    )
    assert isinstance(interaction_id, int)

    saved = next(i for i in get_all_interactions() if i["id"] == interaction_id)
    assert saved["query"] == "Quels sont les horaires de la mairie ?"
    assert saved["metadata"]["mode"] == "RAG"
    assert saved["sources"][0]["metadata"]["source"] == "x.pdf"
    assert saved["feedback"] is None


def test_timestamp_different_pour_chaque_interaction():
    first = log_interaction("q1", "r1", [])
    before = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    second = log_interaction("q2", "r2", [])

    rows = {i["id"]: i for i in get_all_interactions()}
    assert rows[second]["timestamp"] >= before.replace(microsecond=0)
    assert rows[second]["timestamp"] >= rows[first]["timestamp"]


def test_update_feedback():
    interaction_id = log_interaction("Qui est le maire ?", "Madame Pétillante Rigolade.", [])

    assert update_feedback(interaction_id, "positif", "réponse claire", 1) is True

    saved = next(i for i in get_all_interactions() if i["id"] == interaction_id)
    assert saved["feedback"] == "positif"
    assert saved["feedback_value"] == 1
    assert saved["feedback_comment"] == "réponse claire"


def test_update_feedback_interaction_inexistante():
    assert update_feedback(999999, "négatif", None, 0) is False
