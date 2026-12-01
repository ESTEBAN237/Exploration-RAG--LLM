from pathlib import Path

from utils.data_loader import extract_text_from_csv, load_and_parse_files

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "documents"


def test_chargement_du_corpus_de_la_mairie():
    documents = load_and_parse_files(str(DATA_DIR))
    categories = {d["metadata"]["category"] for d in documents}

    # images (.png, .webp) et audio (.wav) sont ignorés, le reste doit être lu
    assert len(documents) >= 25
    assert {"projets", "evenements", "instances", "budget"} <= categories
    assert all(d["page_content"].strip() for d in documents)


def test_csv_lu_avec_ses_colonnes():
    text = extract_text_from_csv(str(DATA_DIR / "budget" / "budget_2024.csv"))
    assert text is not None
    assert len(text.splitlines()) > 2


def test_dossier_inexistant():
    assert load_and_parse_files("dossier/qui/n/existe/pas") == []
