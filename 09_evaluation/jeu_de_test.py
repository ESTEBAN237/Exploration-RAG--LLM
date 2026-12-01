"""
Questions de test et réponses attendues (ground truth) pour évaluer le RAG.

Les réponses attendues viennent des documents du corpus. La dernière question est
volontairement hors sujet : on vérifie que l'assistant sait dire qu'il ne sait pas.
"""

QUESTIONS = [
    "Quel est le nom du Maire ?",
    "Quels ont été les principaux projets en 2023 ?",
    "Quelles sont les horaires d'ouverture de la mairie ?",
    "Résume moi le règlement municipal",
    "Combien de km de pistes cyclables allons nous disposer ?",
    "Bonjour, quel temps fait-il aujourd'hui ?",
]

GROUND_TRUTHS = [
    "Le nom du Maire est Madame Pétillante Rigolade.",
    "Les principaux projets en 2023 concernent la voirie, l'éclairage public, les espaces verts, "
    "l'école primaire, un pôle sportif, la place du marché, la surveillance urbaine, les pistes "
    "cyclables et le tri sélectif.",
    "La mairie est ouverte du lundi au vendredi de 8h30 à 12h00.",
    "Le règlement municipal vise principalement à garantir l'ordre public, la sécurité, la "
    "tranquillité et la salubrité dans la commune pour tous.",
    "Le plan d'action 2026 prévoit environ 2,5 km de nouvelles pistes cyclables sécurisées.",
    "Le système ne peut pas donner la météo en temps réel et suggère de consulter une source externe.",
]

# Réponses et contextes "fabriqués" du notebook de la formation. Ils servent à tester
# la mécanique RAGAS sans avoir besoin d'un index (option --exemple).
EXEMPLE_ANSWERS = [
    "Le nom du Maire est Madame Pétillante Rigolade.",
    "Rénovation de la voirie centrale (750 000 €), modernisation de l'éclairage public (300 000 €), "
    "amélioration des espaces verts (450 000 €), rénovation de l'école primaire (650 000 €), création "
    "du Pôle Sportif Municipal (950 000 €), réaménagement de la place du Marché (500 000 €), système "
    "de surveillance urbaine (400 000 €), pistes cyclables (350 000 €) et tri sélectif avancé (300 000 €).",
    "La mairie de Triffouillis-sur-Loire est ouverte du lundi au vendredi de 8h30 à 12h00. "
    "Elle est fermée le samedi et le dimanche.",
    "Le règlement vise à garantir l'ordre public, la sécurité, la tranquillité et la salubrité sur "
    "l'ensemble du territoire communal. Il s'applique à tous les habitants, visiteurs et usagers de la commune.",
    "Le plan d'action 2026 vise à créer environ 2,5 km de nouveaux aménagements cyclables sécurisés.",
    "Bonjour ! Je ne peux pas fournir d'informations en temps réel sur la météo. Je vous recommande "
    "de consulter un site ou une application météo.",
]

EXEMPLE_CONTEXTS = [
    ["Le Conseil Municipal a élu Madame Pétillante Rigolade comme Maire lors de la séance du 15 juin."],
    ["Rapport d'activité 2023, section Travaux : Rénovation voirie centrale (750k€), Éclairage public LED "
     "(300k€), Réaménagement parcs (450k€).",
     "Annexe budgétaire 2023 : École primaire (650k€), Pôle Sportif (950k€), Place du Marché (500k€), "
     "Caméras surveillance (400k€), Pistes cyclables (350k€), Tri sélectif (300k€)."],
    ["Horaires Mairie : Lundi au Vendredi : 8h30 à 12h00. Samedi, Dimanche : Fermé."],
    ["Article 1 du Règlement Municipal : Le présent règlement a pour objet d'assurer le bon ordre, la "
     "sûreté, la sécurité, la tranquillité et la salubrité publiques sur le territoire de la commune.",
     "Article 2 : Il s'applique à toute personne se trouvant sur le territoire communal."],
    ["Plan Mobilité Douce 2022 2026 : Objectif 2026 : +2.5 km d'aménagements cyclables sécurisés."],
    ["Limites connues de l'agent : ne pas fournir d'informations en temps réel comme la météo. "
     "Suggérer des sources externes."],
]
