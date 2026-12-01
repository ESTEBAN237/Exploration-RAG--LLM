"""
Chargement des documents sources : on parcourt un dossier, on extrait le texte de
chaque fichier selon son extension, et on garde quelques métadonnées (source, catégorie).

La catégorie est simplement le nom du sous dossier (projets, evenements, instances...).
Elle est réutilisée plus tard pour afficher d'où vient une information.
"""

import io
import logging
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_path: str) -> Optional[str]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        pages_text = [page.extract_text() for page in reader.pages]
        text = "\n".join(t for t in pages_text if t).strip()
        logger.info(f"PDF lu : {file_path} ({len(text)} caractères)")
        return text or None
    except Exception as e:
        logger.error(f"Erreur d'extraction PDF sur {file_path} : {e}")
        return None


def extract_text_from_docx(file_path: str) -> Optional[str]:
    try:
        import docx

        doc = docx.Document(file_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        text = "\n".join(paragraphs)
        logger.info(f"DOCX lu : {file_path} ({len(text)} caractères)")
        return text or None
    except Exception as e:
        logger.error(f"Erreur d'extraction DOCX sur {file_path} : {e}")
        return None


def extract_text_from_txt(file_path: str) -> Optional[str]:
    """Pour les .txt et les .md (le Markdown reste du texte)."""
    # on essaie l'UTF-8 d'abord, puis les encodages Windows qu'on croise souvent
    for encoding in ["utf-8", "cp1252", "latin1"]:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                text = f.read().strip()
            logger.info(f"Texte lu ({encoding}) : {file_path} ({len(text)} caractères)")
            return text or None
        except UnicodeDecodeError:
            continue
        except Exception as e:
            logger.error(f"Erreur de lecture sur {file_path} : {e}")
            return None
    logger.error(f"Impossible de décoder le fichier : {file_path}")
    return None


def extract_text_from_csv(file_path: str) -> Optional[str]:
    """Le CSV est transformé en tableau texte, lisible par le LLM."""
    try:
        import pandas as pd
    except ImportError:
        logger.warning("pandas n'est pas installé, les fichiers CSV sont ignorés.")
        return None

    # on ne connaît pas forcément le séparateur ni l'encodage, donc on teste.
    # Un CSV lu avec le mauvais séparateur donne une seule colonne : on le rejette.
    for enc in ["utf-8", "latin1"]:
        for sep in [",", ";", "\t"]:
            try:
                df = pd.read_csv(file_path, encoding=enc, sep=sep)
            except Exception:
                continue
            if not df.empty and df.shape[1] > 1:
                text = df.to_string(index=False)
                logger.info(f"CSV lu : {file_path} ({len(text)} caractères)")
                return text

    logger.warning(f"CSV vide ou illisible : {file_path}")
    return None


def extract_text_from_excel(file_path: str) -> Optional[str]:
    try:
        import pandas as pd

        sheets = pd.read_excel(file_path, sheet_name=None)  # None = toutes les feuilles
        sections = [
            f"Feuille : {name}\n{df.to_string(index=False)}"
            for name, df in sheets.items()
            if not df.empty
        ]
        text = "\n\n".join(sections).strip()
        logger.info(f"Excel lu : {file_path} ({len(text)} caractères)")
        return text or None
    except ImportError:
        logger.warning("pandas ou openpyxl n'est pas installé, les fichiers Excel sont ignorés.")
        return None
    except Exception as e:
        logger.error(f"Erreur d'extraction Excel sur {file_path} : {e}")
        return None


EXTRACTORS = {
    ".pdf": extract_text_from_pdf,
    ".docx": extract_text_from_docx,
    ".txt": extract_text_from_txt,
    ".md": extract_text_from_txt,
    ".csv": extract_text_from_csv,
    ".xlsx": extract_text_from_excel,
    ".xls": extract_text_from_excel,
}


def download_and_extract_zip(url: str, output_dir: str) -> bool:
    """Télécharge une archive inputs.zip et la décompresse dans output_dir."""
    if not url:
        logger.warning("Aucune URL fournie pour le téléchargement.")
        return False
    try:
        logger.info(f"Téléchargement des données depuis {url}")
        response = requests.get(url, timeout=60)
        response.raise_for_status()

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            z.extractall(output_dir)
        logger.info(f"Archive extraite dans {output_dir}")
        return True
    except requests.exceptions.RequestException as e:
        logger.error(f"Erreur réseau pendant le téléchargement : {e}")
    except zipfile.BadZipFile:
        logger.error("Le fichier téléchargé n'est pas une archive ZIP valide.")
    return False


def load_and_parse_files(input_dir: str) -> List[Dict[str, Any]]:
    """Parcourt input_dir récursivement et renvoie la liste des documents lisibles.

    Chaque document a la forme {"page_content": str, "metadata": {...}}, c'est le
    format attendu ensuite par le VectorStoreManager.
    """
    input_path = Path(input_dir)
    if not input_path.is_dir():
        logger.error(f"Le dossier d'entrée n'existe pas : {input_dir}")
        return []

    documents = []
    logger.info(f"Parcours du dossier source : {input_path.resolve()}")

    for file_path in sorted(input_path.rglob("*")):
        if not file_path.is_file():
            continue

        relative_path = file_path.relative_to(input_path)
        extractor = EXTRACTORS.get(file_path.suffix.lower())
        if extractor is None:
            # images, audio... il faudrait passer par l'OCR ou Whisper (voir 02_extraction)
            logger.info(f"Format non pris en charge, ignoré : {relative_path}")
            continue

        text = extractor(str(file_path))
        if not text:
            logger.warning(f"Aucun texte extrait de : {relative_path}")
            continue

        documents.append({
            "page_content": text,
            "metadata": {
                "source": str(relative_path),
                "filename": file_path.name,
                # premier dossier du chemin relatif = catégorie du document
                "category": relative_path.parts[0] if len(relative_path.parts) > 1 else "racine",
                "full_path": str(file_path.resolve()),
            },
        })

    logger.info(f"{len(documents)} documents chargés.")
    return documents
