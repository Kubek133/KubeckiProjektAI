import streamlit as st
import joblib
import pandas as pd
import re
import os
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# --- Konfiguracja strony ---
st.set_page_config(
    page_title="Klasyfikator Spamu NLP",
    layout="wide"
)

# --- Pobieranie zasobów NLTK ---
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)


# Funkcja wykonująca predykcję i wyświetlająca wynik
def predict_and_show(text_to_analyze, model_obj, vectorizer_obj):
    if not model_obj:
        st.error("Błąd: Brak modelu.")
        return

    processed = preprocess_text(text_to_analyze)
    vec_text = vectorizer_obj.transform([processed])
    prediction = model_obj.predict(vec_text)[0]
    proba = model_obj.predict_proba(vec_text)[0]

    st.markdown("### Wynik analizy:")
    col_res1, col_res2 = st.columns([1, 2])

    with col_res1:
        if prediction == 1:
            st.error("SPAM")
            st.markdown(f"**Pewność:** {proba[1] * 100:.2f}%")
        else:
            st.success("HAM (Bezpieczna)")
            st.markdown(f"**Pewność:** {proba[0] * 100:.2f}%")

    with col_res2:
        prob_df = pd.DataFrame({
            'Klasa': ['HAM', 'SPAM'],
            'Prawdopodobieństwo': proba
        })
        st.bar_chart(prob_df.set_index('Klasa'), height=200)


# --- Ładowanie modelu ---
@st.cache_resource
def load_models():
    if not os.path.exists('spam_model.pkl') or not os.path.exists('tfidf_vectorizer.pkl'):
        return None, None
    model = joblib.load('spam_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    return model, vectorizer


model, vectorizer = load_models()

# --- Session State ---
if 'message_input' not in st.session_state:
    st.session_state['message_input'] = ""

# --- Interfejs Aplikacji ---
st.sidebar.title("Nawigacja")
menu = ["Klasyfikator", "Przykłady (Demo)", "Analiza Modelu", "Statystyki Zbioru"]
choice = st.sidebar.radio("Przejdź do:", menu)

st.title("Projekt NLP: Klasyfikacja SPAM vs HAM")
st.markdown("---")

# 1. KLASYFIKATOR (WŁASNY TEKST)

if choice == "Klasyfikator":
    st.header("Sprawdź własną wiadomość")
    st.write("Wpisz lub wklej treść wiadomości, aby sprawdzić, czy jest spamem.")

    user_message = st.text_area("Treść wiadomości:", value=st.session_state['message_input'], height=200)
    st.session_state['message_input'] = user_message

    if st.button("KLASYFIKUJ", type="primary"):
        if not model:
            st.error("Nie znaleziono plików modelu (spam_model.pkl). Uruchom najpierw train_analyze.py.")
        elif not user_message.strip():
            st.warning("Wpisz najpierw jakiś tekst.")
        else:
            predict_and_show(user_message, model, vectorizer)

# 2. PRZYKŁADY (DEMO)
elif choice == "Przykłady (Demo)":
    st.header("Test na gotowych przykładach")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Przykłady SPAM")
        if st.button("Test SPAM #1 (Nagroda)"):
            msg = "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010"
            st.text_area("Treść:", value=msg, height=100, disabled=True)
            predict_and_show(msg, model, vectorizer)
        st.write("---")
        if st.button("Test SPAM #2 (Link)"):
            msg = "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/123 to claim now."
            st.text_area("Treść:", value=msg, height=100, disabled=True)
            predict_and_show(msg, model, vectorizer)

    with col2:
        st.subheader("Przykłady HAM")
        if st.button("Test HAM #1 (Spotkanie)"):
            msg = "Hey, are we still meeting for lunch tomorrow at 12? Let me know."
            st.text_area("Treść:", value=msg, height=100, disabled=True)
            predict_and_show(msg, model, vectorizer)
        st.write("---")
        if st.button("Test HAM #2 (Praca)"):
            msg = "I've finished the project documentation. Can you review it when you have a moment?"
            st.text_area("Treść:", value=msg, height=100, disabled=True)
            predict_and_show(msg, model, vectorizer)


# 3. ANALIZA MODELU (PEŁNA)
elif choice == "Analiza Modelu":
    st.header("Szczegółowa Ewaluacja")

    # --- 0. WEKTORYZACJA ---
    st.subheader("Porównanie Metod Wektoryzacji")
    st.markdown("Porównanie skuteczności **Count Vectorizer** (zliczanie) vs **TF-IDF** (ważenie).")
    if os.path.exists('vectorizer_comparison.png'):
        st.image('vectorizer_comparison.png', caption="Wpływ wektoryzacji na wynik F1-Score")
    else:
        st.info("Brak pliku vectorizer_comparison.png. Uruchom train_analyze.py.")

    st.markdown("---")

    # 1. Tabela wyników
    if os.path.exists('model_comparison.csv'):
        st.subheader("1. Tabela Porównawcza Wszystkich Modeli")
        df_res = pd.read_csv('model_comparison.csv')
        st.dataframe(df_res.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)

    # 2. Wykresy podstawowe
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("2. Macierz pomyłek")
        if os.path.exists('confusion_matrix_best.png'):
            st.image('confusion_matrix_best.png', caption="Confusion Matrix (Najlepszy Model)")
        else:
            st.info("Brak pliku.")
    with c2:
        st.subheader("3. Tuning Hiperparametrów")
        if os.path.exists('hyperparameter_tuning.png'):
            st.image('hyperparameter_tuning.png', caption="Wpływ parametru C na F1-Score")
        else:
            st.info("Brak pliku hyperparameter_tuning.png")

    st.markdown("---")

    # 3. Feature Importance
    st.subheader("4. Analiza Cech (Feature Importance)")
    st.write("Słowa, które mają największy wpływ na zaklasyfikowanie wiadomości jako SPAM:")
    if os.path.exists('feature_importance.png'):
        st.image('feature_importance.png')
    else:
        st.info("Brak pliku feature_importance.png")

    st.markdown("---")

    # 4. Analiza Błędów
    st.subheader("5. Analiza Błędów (Przykłady)")
    st.write("Poniżej znajdują się wiadomości, na których model się pomylił.")

    col_err1, col_err2 = st.columns(2)

    with col_err1:
        st.markdown("**False Positives** (Bezpieczne uznane za Spam)")
        if os.path.exists('error_analysis_FP.csv'):
            df_fp = pd.read_csv('error_analysis_FP.csv')
            if not df_fp.empty:
                st.dataframe(df_fp[['text']], use_container_width=True)
            else:
                st.success("Brak False Positives! Model świetnie rozpoznaje HAM.")
        else:
            st.info("Brak pliku z analizą błędów.")

    with col_err2:
        st.markdown("**False Negatives** (Spam uznany za Bezpieczne)")
        if os.path.exists('error_analysis_FN.csv'):
            df_fn = pd.read_csv('error_analysis_FN.csv')
            if not df_fn.empty:
                st.dataframe(df_fn[['text']], use_container_width=True)
            else:
                st.success("Brak False Negatives! Model wykrył każdy SPAM.")
        else:
            st.info("Brak pliku z analizą błędów.")

# 4. STATYSTYKI ZBIORU
elif choice == "Statystyki Zbioru":
    st.header("Wizualizacja Danych")

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Rozkład klas**")
        if os.path.exists('class_dist.png'):
            st.image('class_dist.png')
    with col2:
        st.write("**Długość wiadomości**")
        if os.path.exists('hist_length.png'):
            st.image('hist_length.png')

    st.markdown("### Chmury słów")
    if os.path.exists('wordcloud_spam.png') and os.path.exists('wordcloud_ham.png'):
        st.image('wordcloud_spam.png', caption="Najczęstsze słowa w SPAMie")
        st.image('wordcloud_ham.png', caption="Najczęstsze słowa w wiadomościach HAM")
    else:
        st.warning("Uruchom train_analyze.py, aby wygenerować chmury słów.")

st.sidebar.markdown("---")
st.sidebar.caption("Projekt zaliczeniowy NLP")