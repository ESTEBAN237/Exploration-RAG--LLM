"""
Page d'analyse des interactions et des feedbacks enregistrés en base.

Streamlit détecte automatiquement les fichiers du dossier pages/ et ajoute
la page dans le menu de l'application.
"""

import logging
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# la page est lancée depuis pages/, on ajoute le dossier parent au path pour importer utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.database import get_all_interactions  # noqa: E402

st.set_page_config(page_title="Feedbacks", page_icon="📊", layout="wide")
st.title("Interactions et feedbacks")
st.caption("Dernières interactions enregistrées dans la base de données.")


@st.cache_data(ttl=60)
def load_data():
    df = pd.DataFrame(get_all_interactions(limit=500))
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["mode"] = df["metadata"].apply(lambda m: m.get("mode") if isinstance(m, dict) else None)
    return df.sort_values("timestamp", ascending=False)


if st.button("Rafraîchir les données"):
    st.cache_data.clear()

try:
    df = load_data()
except Exception as e:
    logging.exception("Erreur au chargement des interactions")
    st.error(f"Impossible de lire la base : {e}")
    st.stop()

if df.empty:
    st.warning("Aucune interaction enregistrée pour le moment.")
    st.stop()

st.info(f"{len(df)} interactions trouvées.")
tab_stats, tab_data = st.tabs(["Statistiques", "Données brutes"])

with tab_stats:
    notes = df["feedback_value"].dropna()

    if notes.empty:
        st.info("Aucun feedback n'a encore été donné.")
    else:
        positifs = int((notes == 1).sum())
        negatifs = int((notes == 0).sum())
        total = len(notes)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Feedbacks reçus", total)
        col2.metric("Positifs", positifs, f"{positifs / total:.0%}")
        col3.metric("Négatifs", negatifs, f"{negatifs / total:.0%}", delta_color="inverse")
        col4.metric("Taux de réponse", f"{total / len(df):.0%}",
                    help="part des réponses qui ont reçu un feedback")

        repartition = pd.DataFrame({
            "Type": ["Positif", "Négatif"],
            "Nombre": [positifs, negatifs],
        })
        repartition["Texte"] = [f"{n} ({n / total:.0%})" for n in repartition["Nombre"]]
        fig = px.bar(
            repartition, x="Type", y="Nombre", color="Type", text="Texte",
            color_discrete_map={"Positif": "#00CC96", "Négatif": "#EF553B"},
            title="Répartition des feedbacks",
        )
        st.plotly_chart(fig, width="stretch")

        # satisfaction selon le mode : est ce que les réponses RAG sont mieux notées ?
        par_mode = (
            df.dropna(subset=["feedback_value"])
            .groupby("mode")["feedback_value"]
            .agg(["mean", "count"])
            .reset_index()
        )
        if not par_mode.empty:
            par_mode["satisfaction"] = par_mode["mean"] * 100
            fig_mode = px.bar(
                par_mode, x="mode", y="satisfaction", text="count",
                title="Satisfaction (%) par mode de réponse (nombre de feedbacks au dessus)",
                labels={"mode": "Mode", "satisfaction": "% de feedbacks positifs"},
            )
            st.plotly_chart(fig_mode, width="stretch")

        if df["timestamp"].dt.date.nunique() > 1:
            par_jour = (
                df.dropna(subset=["feedback_value"])
                .assign(date=lambda d: d["timestamp"].dt.date)
                .groupby("date")["feedback_value"]
                .agg(positifs=lambda s: (s == 1).sum(), negatifs=lambda s: (s == 0).sum())
                .reset_index()
            )
            fig_jour = go.Figure()
            fig_jour.add_trace(go.Scatter(x=par_jour["date"], y=par_jour["positifs"],
                                          mode="lines+markers", name="Positifs",
                                          line=dict(color="#00CC96")))
            fig_jour.add_trace(go.Scatter(x=par_jour["date"], y=par_jour["negatifs"],
                                          mode="lines+markers", name="Négatifs",
                                          line=dict(color="#EF553B")))
            fig_jour.update_layout(title="Évolution des feedbacks par jour",
                                   xaxis_title="Date", yaxis_title="Nombre de feedbacks")
            st.plotly_chart(fig_jour, width="stretch")

with tab_data:
    affichage = df[["timestamp", "query", "response", "mode", "feedback", "feedback_comment", "id"]].rename(
        columns={
            "timestamp": "Date (UTC)",
            "query": "Question",
            "response": "Réponse",
            "mode": "Mode",
            "feedback": "Feedback",
            "feedback_comment": "Commentaire",
            "id": "ID",
        }
    )
    st.dataframe(affichage, width="stretch", hide_index=True)

    st.subheader("Détail d'une interaction")
    selected_id = st.selectbox("ID de l'interaction", options=df["id"].tolist())
    row = df[df["id"] == selected_id].iloc[0]

    st.markdown(f"**Question :** {row['query']}")
    st.markdown(f"**Réponse :** {row['response']}")
    st.markdown(f"**Feedback :** {row['feedback'] or 'aucun'} {row['feedback_comment'] or ''}")

    meta = row["metadata"]
    if isinstance(meta, dict):
        st.markdown(f"**Mode :** {meta.get('mode', 'N/A')} (confiance {meta.get('confidence', 0):.2f})")
        st.markdown(f"**Raison :** {meta.get('reason', 'N/A')}")

    sources = row["sources"]
    if isinstance(sources, list) and sources:
        st.markdown("**Sources utilisées :**")
        for i, src in enumerate(sources):
            src_meta = src.get("metadata", {})
            with st.expander(f"Source {i + 1} : {src_meta.get('source', 'N/A')} (score {src.get('score', 0):.1f}%)"):
                st.text(src.get("text", ""))
    else:
        st.write("Aucune source enregistrée pour cette interaction.")
