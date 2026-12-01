"""
Stockage des interactions dans une base SQLite via SQLAlchemy.

Chaque question posée est enregistrée avec la réponse, les sources utilisées, le mode
(RAG ou DIRECT) et plus tard le feedback de l'utilisateur. C'est ce qui permet de
voir quelles réponses sont mal notées et d'améliorer le système.
"""

import datetime
import logging
from typing import Optional

from sqlalchemy import JSON, Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import DATABASE_DIR, DATABASE_URL

logger = logging.getLogger(__name__)

if DATABASE_URL.startswith("sqlite:///"):
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

# check_same_thread=False : Streamlit peut appeler la base depuis plusieurs threads
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False}, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def _now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


class Interaction(Base):
    __tablename__ = "interactions"

    id = Column(Integer, primary_key=True)
    # Attention à bien passer la fonction et pas son résultat 
    timestamp = Column(DateTime, default=_now_utc)
    query = Column(Text, nullable=False)
    response = Column(Text)
    sources = Column(JSON)          # liste de dicts {text, metadata, score}
    query_metadata = Column(JSON)   # mode RAG/DIRECT, confiance, raison
    feedback = Column(String(20))   # "positif" / "négatif"
    feedback_value = Column(Integer)  # 1 positif, 0 négatif, NULL si pas de retour
    feedback_comment = Column(Text)


def init_db():
    try:
        Base.metadata.create_all(engine)
    except SQLAlchemyError as e:
        logger.error(f"Erreur à la création de la table : {e}")


init_db()


def log_interaction(query: str, response: str, sources: list, metadata: Optional[dict] = None) -> Optional[int]:
    """Enregistre une interaction et renvoie son id (utile pour y rattacher le feedback)."""
    db = SessionLocal()
    try:
        interaction = Interaction(
            query=query,
            response=response,
            sources=sources,
            query_metadata=metadata,
        )
        db.add(interaction)
        db.commit()
        db.refresh(interaction)
        mode = (metadata or {}).get("mode", "?")
        logger.info(f"Interaction {interaction.id} enregistrée (mode {mode})")
        return interaction.id
    except SQLAlchemyError as e:
        logger.error(f"Erreur à l'enregistrement de l'interaction : {e}")
        db.rollback()
        return None
    finally:
        db.close()


def update_feedback(interaction_id: int, feedback: str, feedback_comment: Optional[str] = None,
                    feedback_value: Optional[int] = None) -> bool:
    """Ajoute (ou remplace) le feedback d'une interaction existante."""
    db = SessionLocal()
    try:
        interaction = db.query(Interaction).filter(Interaction.id == interaction_id).first()
        if interaction is None:
            logger.warning(f"Interaction {interaction_id} introuvable pour le feedback.")
            return False

        interaction.feedback = feedback
        interaction.feedback_value = feedback_value
        interaction.feedback_comment = feedback_comment
        db.commit()
        logger.info(f"Feedback enregistré pour l'interaction {interaction_id}")
        return True
    except SQLAlchemyError as e:
        logger.error(f"Erreur à la mise à jour du feedback {interaction_id} : {e}")
        db.rollback()
        return False
    finally:
        db.close()


def get_all_interactions(limit: int = 100) -> list:
    """Dernières interactions, les plus récentes d'abord, sous forme de dicts."""
    db = SessionLocal()
    try:
        rows = db.query(Interaction).order_by(Interaction.timestamp.desc()).limit(limit).all()
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp,
                "query": r.query,
                "response": r.response,
                "sources": r.sources,
                "metadata": r.query_metadata,
                "feedback": r.feedback,
                "feedback_value": r.feedback_value,
                "feedback_comment": r.feedback_comment,
            }
            for r in rows
        ]
    except SQLAlchemyError as e:
        logger.error(f"Erreur à la lecture des interactions : {e}")
        return []
    finally:
        db.close()
