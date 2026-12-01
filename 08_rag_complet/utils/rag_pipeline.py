"""
Le coeur du RAG, sans aucune dépendance à Streamlit :
    question  >  classification  >  recherche FAISS  >  prompt augmenté  >  réponse Mistral

Le fait de l'avoir sorti de l'interface permet de le réutiliser tel quel dans le
script d'évaluation RAGAS (09_evaluation) et dans les tests.
"""

import logging
from typing import Any, Dict, Optional

from .prompts import direct_prompt, rag_no_result_prompt, rag_prompt

logger = logging.getLogger(__name__)


def format_context(docs) -> str:
    return "\n\n".join(
        f"[Source : {d['metadata'].get('source', 'inconnue')} | score {d['score']:.1f}%]\n{d['text']}"
        for d in docs
    )


def answer_question(question: str, vector_store, classifier, client, model: str,
                    k: int = 5, min_score: Optional[float] = None,
                    temperature: float = 0.2) -> Dict[str, Any]:
    """Traite une question de bout en bout et renvoie la réponse avec tout ce qui a servi à la produire."""
    needs_rag, confidence, reason = classifier.needs_rag(question)
    logger.info(f"Mode {'RAG' if needs_rag else 'DIRECT'} (confiance {confidence:.2f}) : {reason}")

    docs = vector_store.search(question, k=k, min_score=min_score) if needs_rag else []

    if needs_rag and docs:
        system_prompt = rag_prompt(format_context(docs))
    elif needs_rag:
        system_prompt = rag_no_result_prompt()
    else:
        system_prompt = direct_prompt()

    response = client.chat.complete(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        # température basse : on veut des réponses factuelles, collées au contexte
        temperature=temperature,
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": [{"text": d["text"], "metadata": d["metadata"], "score": d["score"]} for d in docs],
        "metadata": {"mode": "RAG" if needs_rag else "DIRECT", "confidence": confidence, "reason": reason},
    }
