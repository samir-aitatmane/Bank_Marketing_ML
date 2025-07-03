import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score

@st.cache_data
def load_clean_data():
    df = pd.read_csv("bank_clean.csv")
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = df.select_dtypes(include=['int64', 'float64']).drop(columns=['y']).columns.tolist()
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df_encoded, cat_cols, num_cols

@st.cache_data(show_spinner=True)
def train_models_with_pca(df, n_components=5):
    X = df.drop("y", axis=1)
    y = df["y"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    X_pca_df = pd.DataFrame(X_pca, columns=[f"PC{i+1}" for i in range(n_components)])

    X_train, X_test, y_train, y_test = train_test_split(X_pca_df, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Régression Logistique": LogisticRegression(max_iter=1000, random_state=42),
        "Arbre de Décision": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, random_state=42)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        results[name] = {
            "model": model,
            "accuracy": acc,
            "roc_auc": auc
        }

    return scaler, pca, results, X.columns.tolist()

def predict_single_auto(input_data, model, scaler, pca, full_feature_names):
    # input_data est un dict avec colonnes numériques + One-Hot pour catégorielles (keys dynamiques)
    df_input = pd.DataFrame([input_data])

    # Ajouter les colonnes manquantes à 0
    for col in full_feature_names:
        if col not in df_input.columns:
            df_input[col] = 0

    df_input = df_input[full_feature_names]  # Ordre des colonnes conforme
    X_scaled = scaler.transform(df_input)
    X_pca = pca.transform(X_scaled)
    pred = model.predict(X_pca)[0]
    proba = model.predict_proba(X_pca)[0][1]
    return pred, proba

def main():
    st.set_page_config(page_title="Prédiction Bancaire Automatique", layout="centered")
    st.title("🏦 Prédiction d'Abonnement Bancaire (Saisie libre + Encodage auto + PCA)")

    df_encoded, cat_cols, num_cols = load_clean_data()
    scaler, pca, metrics, feature_names = train_models_with_pca(df_encoded)

    st.sidebar.header("Choix du Modèle")
    selected_model = st.sidebar.selectbox("Choisissez un modèle :", list(metrics.keys()))
    model = metrics[selected_model]["model"]

    st.sidebar.header("Saisie des caractéristiques client")

    input_data = {}

    # Saisie numérique
    for col in num_cols:
        val = st.sidebar.number_input(f"{col}", value=float(df_encoded[col].median()), format="%.2f")
        input_data[col] = val

    # Saisie libre texte pour catégorielles, encodage automatique en One-Hot
    for col in cat_cols:
        val = st.sidebar.text_input(f"{col} (ex: {df_encoded.columns[df_encoded.columns.str.startswith(col+'_')].str.replace(col+'_','').tolist()[0] if any(df_encoded.columns.str.startswith(col+'_')) else 'valeur'})").strip()
        if val != "":
            key = f"{col}_{val}"
            input_data[key] = 1

    if st.sidebar.button("Prédire"):
        try:
            pred, proba = predict_single_auto(input_data, model, scaler, pca, feature_names)
            st.subheader(f"Résultat ({selected_model})")
            st.markdown(f"### 📌 Prédiction : **{'Oui' if pred == 1 else 'Non'}**")
            st.markdown(f"### 📊 Probabilité d'abonnement : **{proba:.2%}**")
        except Exception as e:
            st.error(f"Erreur lors de la prédiction : {e}")

    st.markdown("---")
    st.header("📈 Performances des Modèles")
    for name, data in metrics.items():
        st.write(f"**{name}**")
        st.write(f"- Accuracy : `{data['accuracy']:.4f}`")
        st.write(f"- ROC AUC : `{data['roc_auc']:.4f}`")
        st.markdown("---")

if __name__ == "__main__":
    main()
