import os
import sys
import tempfile
from pathlib import Path

# Les tests ne doivent jamais toucher la vraie base ni appeler l'API Mistral :
# on force une base SQLite temporaire et une clé vide AVANT d'importer utils.config
_tmp = tempfile.mkdtemp(prefix="rag_tests_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_tmp) / 'test.db'}"
os.environ["MISTRAL_API_KEY"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
