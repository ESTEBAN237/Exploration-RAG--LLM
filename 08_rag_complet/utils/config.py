"""Configuration centrale de l'application RAG (chemins, modèles, paramètres)."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BASE_DIR.parent

# un seul .env à la racine du dépôt sert pour toutes les étapes.
load_dotenv()
load_dotenv(REPO_DIR / ".env")

# Clé API
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    print("Attention : la clé API Mistral (MISTRAL_API_KEY) n'est pas définie dans le fichier .env")

# Modèles Mistral
EMBEDDING_MODEL = "mistral-embed"
CHAT_MODEL = os.getenv("MODEL_NAME", "mistral-small-latest")

# Indexation
# Par défaut on indexe le corpus de la mairie du dossier data/, mais on peut pointer
# ailleurs avec la variable INPUT_DIR ou l'option --input-dir de indexer.py
INPUT_DIR = os.getenv("INPUT_DIR", str(REPO_DIR / "data" / "documents"))
VECTOR_DB_DIR = BASE_DIR / "vector_db"
FAISS_INDEX_FILE = str(VECTOR_DB_DIR / "faiss_index.idx")
DOCUMENT_CHUNKS_FILE = str(VECTOR_DB_DIR / "document_chunks.pkl")

CHUNK_SIZE = 1500           # en caractères, ça fait environ 350 à 400 tokens en français
CHUNK_OVERLAP = 150         # chevauchement entre deux chunks consécutifs
EMBEDDING_BATCH_SIZE = 32   # nombre de chunks envoyés par appel à l'API d'embedding

# Recherche
SEARCH_K = 5                # nombre de chunks récupérés par défaut

# Base de données des interactions (questions, réponses, feedbacks)
DATABASE_DIR = BASE_DIR / "database"
DATABASE_FILE = DATABASE_DIR / "interactions.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATABASE_FILE}")

# Application
APP_TITLE = "Assistant RAG"
COMMUNE_NAME = "Triffouillis-sur-Loire"
