"""
Classification des questions : est ce qu'il faut aller chercher dans les documents (RAG)
ou est ce que le modèle peut répondre directement ?

Pour un "bonjour" ou un "merci", lancer une recherche vectorielle ne sert à rien et
peut même polluer la réponse avec des extraits hors sujet. On fait donc le tri en
trois temps, du moins coûteux au plus coûteux :
    1. expressions régulières pour les salutations et formules de politesse
    2. mots clés liés à la commune
    3. en dernier recours, on demande au LLM de trancher
"""

import logging
import re
from typing import Tuple

from .config import CHAT_MODEL, COMMUNE_NAME, MISTRAL_API_KEY

logger = logging.getLogger(__name__)

COMMUNE_KEYWORDS = [
    COMMUNE_NAME.lower(), "triffouillis", "trifouillis",
    "mairie", "commune", "ville", "municipal", "municipale", "municipalité",
    "conseil", "maire", "adjoint", "élu", "élus", "service", "services",
    "horaire", "horaires", "ouverture", "fermeture", "adresse", "contact",
    "document", "formulaire", "démarche", "démarches", "administrative",
    "urbanisme", "permis", "construction", "travaux", "projet", "projets",
    "école", "crèche", "garderie", "cantine", "scolaire",
    "association", "sport", "culture", "loisir", "bibliothèque",
    "événement", "événements", "manifestation", "fête", "festival", "marché",
    "transport", "bus", "circulation", "stationnement", "parking", "voirie",
    "déchet", "déchets", "poubelle", "recyclage", "environnement",
    "impôt", "taxe", "budget", "finance", "règlement",
]

GENERAL_PATTERNS = [
    r"^(bonjour|salut|hello|coucou|hey|bonsoir)[\s\.,!]*$",
    r"^(merci|thanks|thank you|je te remercie|merci beaucoup)[\s\.,!]*$",
    r"^(comment ça va|ça va|comment vas[ -]tu|comment allez[ -]vous)[\s\.,!?]*$",
    r"^(au revoir|bye|à bientôt|à plus tard|à la prochaine)[\s\.,!]*$",
    r"^(qui es[ -]tu|qu'es[ -]tu|que fais[ -]tu|comment fonctionnes[ -]tu|tu es quoi)[\s\?]*$",
    r"^(aide|help|sos|besoin d'aide)[\s\.,!?]*$",
]

CLASSIFIER_PROMPT = f"""Tu es un classificateur de requêtes pour l'assistant virtuel de la commune de {COMMUNE_NAME}.
Tu dois dire si la question nécessite une recherche dans la base de connaissances de la commune.

Réponds UNIQUEMENT par "RAG" ou "DIRECT", suivi d'une explication très courte :
RAG si la question porte sur des informations propres à {COMMUNE_NAME} (services, événements, projets, horaires, élus...)
DIRECT si c'est une salutation, une question de culture générale ou une question qui ne concerne pas la commune.

Exemples :
Question : "Bonjour, comment ça va ?"
Réponse : DIRECT : simple salutation

Question : "Quels sont les horaires de la mairie ?"
Réponse : RAG : information spécifique à la commune

Question : "Qui est le maire actuel ?"
Réponse : RAG : information spécifique à la commune

Question : "Qu'est ce que l'intelligence artificielle ?"
Réponse : DIRECT : question de culture générale
"""


class QueryClassifier:

    def __init__(self, client=None):
        if client is None and MISTRAL_API_KEY:
            from mistralai.client import Mistral

            client = Mistral(api_key=MISTRAL_API_KEY)
        self.mistral_client = client

        # \b évite les faux positifs du genre "bus" trouvé dans "abus"
        self._keyword_regex = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in COMMUNE_KEYWORDS) + r")\b"
        )

    def needs_rag(self, query: str) -> Tuple[bool, float, str]:
        """Renvoie (besoin_rag, confiance, raison)."""
        query_lower = query.lower().strip()

        # 1. salutations, remerciements...
        for pattern in GENERAL_PATTERNS:
            if re.match(pattern, query_lower):
                return False, 0.95, "Question générale ou salutation"

        # 2. mots clés liés à la commune
        found = sorted(set(self._keyword_regex.findall(query_lower)))
        if found:
            return True, 0.9, f"Mots clés liés à la commune : {', '.join(found)}"

        # 3. cas ambigu : on demande au LLM
        if self.mistral_client is not None:
            return self._classify_with_llm(query)

        # sans API, on tranche avec une heuristique très simple
        if len(query.split()) > 5:
            return True, 0.6, "Question longue, RAG par précaution"
        return False, 0.5, "Aucun critère spécifique détecté"

    def _classify_with_llm(self, query: str) -> Tuple[bool, float, str]:
        try:
            response = self.mistral_client.chat.complete(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": CLASSIFIER_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.1,  # on veut une réponse stable, pas créative
                max_tokens=50,
            )
            result = response.choices[0].message.content.strip()
            logger.info(f"Classification LLM pour '{query}' : {result}")
        except Exception as e:
            # en cas de souci avec l'API, mieux vaut chercher dans les documents pour rien
            # que rater une information
            logger.error(f"Erreur pendant la classification LLM : {e}")
            return True, 0.5, f"Erreur de classification ({e}), RAG par défaut"

        label = result.upper()
        reason = re.sub(r"^(RAG|DIRECT)\s*[:\-]?\s*", "", result, flags=re.IGNORECASE)
        if label.startswith("RAG"):
            return True, 0.85, reason or "Classé RAG par le LLM"
        if label.startswith("DIRECT"):
            return False, 0.85, reason or "Classé DIRECT par le LLM"
        return True, 0.6, "Réponse du classificateur ambiguë, RAG par précaution"
