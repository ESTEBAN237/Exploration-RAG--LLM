import pytest

import utils.vector_store as vs
from tests.fakes import FakeMistral

DOCUMENTS = [
    {"page_content": "La mairie est ouverte du lundi au vendredi de 8h30 à 12h00.",
     "metadata": {"source": "infos/horaires.txt", "filename": "horaires.txt", "category": "infos"}},
    {"page_content": "Le marché de Noël aura lieu place du Grand Chêne les 16 et 17 décembre.",
     "metadata": {"source": "evenements/noel.txt", "filename": "noel.txt", "category": "evenements"}},
    {"page_content": "Le budget de la rénovation de la voirie centrale est de 750 000 euros.",
     "metadata": {"source": "projets/voirie.txt", "filename": "voirie.txt", "category": "projets"}},
]


@pytest.fixture
def store(tmp_path, monkeypatch):
    # index et chunks écrits dans un dossier temporaire, pas dans vector_db/
    monkeypatch.setattr(vs, "FAISS_INDEX_FILE", str(tmp_path / "index.idx"))
    monkeypatch.setattr(vs, "DOCUMENT_CHUNKS_FILE", str(tmp_path / "chunks.pkl"))
    manager = vs.VectorStoreManager(client=FakeMistral())
    manager.build_index(DOCUMENTS)
    return manager


def test_index_construit(store):
    assert store.index.ntotal == 3
    assert len(store.document_chunks) == 3


def test_recherche_renvoie_le_bon_document(store):
    results = store.search("mairie ouverte lundi vendredi", k=1)
    assert results[0]["metadata"]["source"] == "infos/horaires.txt"
    # vecteurs normalisés + produit scalaire = cosinus, donc score entre 0 et 100
    assert 0 < results[0]["score"] <= 100


def test_score_minimum_filtre_les_resultats(store):
    tous = store.search("marché de Noël", k=3)
    filtres = store.search("marché de Noël", k=3, min_score=0.99)
    assert len(tous) == 3
    assert len(filtres) < len(tous)


def test_index_recharge_depuis_le_disque(store):
    nouveau = vs.VectorStoreManager(client=FakeMistral())
    assert nouveau.index.ntotal == 3
    assert nouveau.search("voirie budget", k=1)[0]["metadata"]["category"] == "projets"


def test_pas_d_index_si_l_api_echoue(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, "FAISS_INDEX_FILE", str(tmp_path / "index.idx"))
    monkeypatch.setattr(vs, "DOCUMENT_CHUNKS_FILE", str(tmp_path / "chunks.pkl"))

    client = FakeMistral()

    def boom(**kwargs):
        raise RuntimeError("API indisponible")

    client.embeddings.create = boom
    manager = vs.VectorStoreManager(client=client)
    manager.build_index(DOCUMENTS)

    assert manager.index is None
    assert not (tmp_path / "index.idx").exists()
