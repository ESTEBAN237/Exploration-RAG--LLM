"""
Construit la base de connaissances : lecture des documents, découpage en chunks,
embeddings Mistral et création de l'index FAISS (sauvegardé dans vector_db/).

    python indexer.py
    python indexer.py --input-dir ../data/markdown       (indexer les .md produits par Docling)
    python indexer.py --data-url https://.../inputs.zip  (télécharger le corpus avant)
"""

import argparse
import logging
from typing import Optional

from utils.config import INPUT_DIR
from utils.data_loader import download_and_extract_zip, load_and_parse_files
from utils.vector_store import VectorStoreManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")


def run_indexing(input_directory: str, data_url: Optional[str] = None):
    logging.info("Démarrage de l'indexation")

    # téléchargement optionnel du corpus
    if data_url:
        if not download_and_extract_zip(data_url, input_directory):
            # on s'arrête plutôt que d'indexer d'anciens fichiers sans le savoir
            logging.error("Téléchargement raté, indexation annulée.")
            return

    # lecture et extraction du texte
    documents = load_and_parse_files(input_directory)
    if not documents:
        logging.warning("Aucun document lu, vérifie le contenu du dossier d'entrée.")
        return

    # chunks + embeddings + index FAISS
    vector_store = VectorStoreManager()
    vector_store.build_index(documents)

    logging.info(f"Documents traités : {len(documents)}")
    if vector_store.index is not None:
        logging.info(f"Chunks indexés : {vector_store.index.ntotal}")
    else:
        logging.warning("L'index n'a pas pu être créé.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexation des documents pour le RAG")
    parser.add_argument("--input-dir", default=INPUT_DIR,
                        help=f"dossier des documents sources (défaut : {INPUT_DIR})")
    parser.add_argument("--data-url", default=None,
                        help="URL optionnelle d'une archive inputs.zip à télécharger")
    args = parser.parse_args()

    run_indexing(args.input_dir, args.data_url)
