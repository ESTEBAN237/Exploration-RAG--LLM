"""
Chatbot simple avec Streamlit et l'API Mistral, SANS RAG.

C'est le point de départ : le modèle ne répond qu'avec ses connaissances générales.
Si on lui demande les horaires de la mairie de Triffouillis, il ne peut pas savoir,
et c'est justement ce manque que le RAG va combler à l'étape suivante.

Lancement : streamlit run app.py
"""

import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from mistralai.client import Mistral

# le .env est à la racine du dépôt, un dossier au dessus
load_dotenv()
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(module)s : %(message)s",
)

st.set_page_config(page_title="Assistant Mairie", page_icon="🏛️")

api_key = os.getenv("MISTRAL_API_KEY")
model = os.getenv("MODEL_NAME", "mistral-large-latest")

if not api_key:
    st.error("Clé API Mistral introuvable. Ajoute MISTRAL_API_KEY dans le fichier .env.")
    st.stop()

client = Mistral(api_key=api_key)

SYSTEM_PROMPT = (
    "Tu es l'assistant virtuel de la mairie de Triffouillis-sur-Loire. "
    "Réponds aux questions des citoyens de manière claire, polie et concise. "
    "Si tu ne connais pas une information propre à la commune, dis le simplement."
)
WELCOME_MESSAGE = "Bonjour, je suis l'assistant virtuel de la mairie. Comment puis-je vous aider ?"

# Streamlit relance tout le script à chaque interaction, donc l'historique doit
# vivre dans st.session_state sinon il est perdu à chaque message.
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]


def construire_prompt_session(messages, max_messages=10):
    """Prompt système + les derniers échanges, pour que le modèle ait le fil de la conversation.

    On limite à max_messages pour ne pas envoyer un historique qui grossit sans fin
    (ça coûte des tokens et ça finit par dépasser la fenêtre de contexte).
    """
    recent_messages = messages[-max_messages:]
    return [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {"role": m["role"], "content": m["content"]} for m in recent_messages
    ]


def generer_reponse(prompt_messages):
    try:
        logging.info(f"Envoi de {len(prompt_messages)} messages à l'API Mistral")
        response = client.chat.complete(
            model=model,
            messages=prompt_messages,
            temperature=0.3,
        )
        if response.choices:
            contenu = response.choices[0].message.content
            # Mistral Large renvoie une liste (réflexion + texte) : on ne garde que le texte
            if isinstance(contenu, list):
                contenu = "".join(b.text for b in contenu if getattr(b, "type", None) == "text")
            return contenu
        
   
        return "Désolé, l'API n'a pas renvoyé de réponse."
    except Exception as e:
        logging.exception("Erreur pendant l'appel à client.chat.complete")
        st.error(f"Erreur lors de la génération de la réponse : {e}")
        return "Une erreur technique s'est produite, réessayez dans un instant."


st.title("Assistant virtuel de la mairie")
st.caption(f"Modèle utilisé : {model}")

with st.sidebar:
    if st.button("Effacer la conversation", width="stretch"):
        st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input("Posez votre question ici..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.text("...")
        response_content = generer_reponse(construire_prompt_session(st.session_state.messages))
        placeholder.write(response_content)

    st.session_state.messages.append({"role": "assistant", "content": response_content})

st.divider()
st.caption("Réalisé par Esteban MEZAZEM, formation OpenClassrooms « Mettez en place un RAG pour un LLM »")
