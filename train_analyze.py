import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    classification_report
from wordcloud import WordCloud
import joblib

# KONFIGURACJA NLTK
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ETAP 1: Wczytanie i eksploracja danych
print("--- ETAP 1: Wczytanie danych ---")
try:
    df = pd.read_csv('spam_NLP.csv', encoding='utf-8')

    actual_columns = df.columns.tolist()
    if len(actual_columns) < 2:
        print("BŁĄD: Plik CSV musi mieć co najmniej dwie kolumny.")
        exit()

    col_label_name = actual_columns[0]
    col_text_name = actual_columns[1]

    df = df.rename(columns={col_label_name: 'label', col_text_name: 'text'})
    df = df[['label', 'text']]

    unique_labels = df['label'].unique()
    if any(str(x) in ['0', '1', '0.0', '1.0'] for x in unique_labels):
        print("Wykryto etykiety numeryczne. Zamieniam: 0 -> ham, 1 -> spam")
        df['label'] = df['label'].astype(str).map(
            {'0': 'ham', '1': 'spam', '0.0': 'ham', '1.0': 'spam', 'ham': 'ham', 'spam': 'spam'})

    df = df.dropna(subset=['label', 'text'])
    df['length'] = df['text'].apply(len)

except Exception as e:
    print(f"BŁĄD KRYTYCZNY: {e}")
    exit()

print("\n=== DANE DO SPRAWOZDANIA (TABELA 1) ===")
print(f"Całkowita liczba próbek: {len(df)}")
print(f"Liczba HAM: {len(df[df['label']=='ham'])}")
print(f"Liczba SPAM: {len(df[df['label']=='spam'])}")

# Procenty
ham_pct = (len(df[df['label']=='ham']) / len(df)) * 100
spam_pct = (len(df[df['label']=='spam']) / len(df)) * 100
print(f"Rozkład: HAM {ham_pct:.1f}% | SPAM {spam_pct:.1f}%")

# Średnie długości
avg_ham = df[df['label']=='ham']['length'].mean()
avg_spam = df[df['label']=='spam']['length'].mean()
print(f"Średnia długość HAM: {avg_ham:.2f} znaków")
print(f"Średnia długość SPAM: {avg_spam:.2f} znaków")
print("===========================================\n")

# --- Wizualizacje Wstępne ---
print("Generowanie wizualizacji...")
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='length', hue='label', bins=50, kde=True)
plt.title('Rozkład długości wiadomości')
plt.savefig('hist_length.png')

plt.figure(figsize=(6, 4))
sns.countplot(x='label', data=df)
plt.title('Rozkład klas')
plt.savefig('class_dist.png')


# --- WordClouds ---
def clean_for_wordcloud(text):
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'&\w+;', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text


df['text_viz'] = df['text'].apply(clean_for_wordcloud)
wc_spam = WordCloud(width=800, height=400, background_color='white', stopwords=stop_words).generate(
    " ".join(df[df['label'] == 'spam']['text_viz']))
wc_spam.to_file('wordcloud_spam.png')
wc_ham = WordCloud(width=800, height=400, background_color='white', stopwords=stop_words).generate(
    " ".join(df[df['label'] == 'ham']['text_viz']))
wc_ham.to_file('wordcloud_ham.png')

# ETAP 2: Preprocessing
print("--- ETAP 2: Preprocessing ---")


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)


df['clean_text'] = df['text'].apply(preprocess_text)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# ETAP 3: Podział Danych
print("--- ETAP 3: Podział danych ---")
df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label_num'])
X_train_raw = df_train['clean_text']
X_test_raw = df_test['clean_text']
y_train = df_train['label_num']
y_test = df_test['label_num']

# ETAP 3.3 - 5: PORÓWNANIE WEKTORYZACJI (Count vs TF-IDF)
print("--- PORÓWNANIE WEKTORYZACJI (Count vs TF-IDF) ---")

vectorizers = {
    'Count Vectorizer (BoW)': CountVectorizer(max_features=3000),
    'TF-IDF': TfidfVectorizer(max_features=3000)
}

models_to_test = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'SVM': SVC(kernel='linear'),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)  # Dodany Random Forest
}

comparison_results = []

for vec_name, vectorizer in vectorizers.items():
    print(f"Testowanie wektoryzacji: {vec_name}...")
    X_train_vec = vectorizer.fit_transform(X_train_raw)
    X_test_vec = vectorizer.transform(X_test_raw)

    for model_name, model in models_to_test.items():
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)

        comparison_results.append({
            'Vectorizer': vec_name,
            'Model': model_name,
            'F1-Score': f1_score(y_test, y_pred),
            'Accuracy': accuracy_score(y_test, y_pred)
        })

# Zapis wyników porównania wektoryzacji
comp_df = pd.DataFrame(comparison_results)
comp_df.to_csv('vectorizer_comparison_results.csv', index=False)

# Wykres porównawczy wektoryzacji
plt.figure(figsize=(10, 6))
sns.barplot(data=comp_df, x='Model', y='F1-Score', hue='Vectorizer')
plt.title('Wpływ metody wektoryzacji na wynik F1')
plt.ylim(0.8, 1.0)
plt.xticks(rotation=15)
plt.savefig('vectorizer_comparison.png')
print("- Zapisano vectorizer_comparison.png")


# ETAP 5 Zbieranie wyników głównych (tylko TF-IDF)
results = []
for res in comparison_results:
    if res['Vectorizer'] == 'TF-IDF':
        pass


print("\n--- Trening modeli na wybranym TF-IDF (dla pełnej tabeli wyników) ---")
final_vectorizer = TfidfVectorizer(max_features=3000)
X_train_final = final_vectorizer.fit_transform(X_train_raw)
X_test_final = final_vectorizer.transform(X_test_raw)

for name, model in models_to_test.items():
    model.fit(X_train_final, y_train)
    y_pred = model.predict(X_test_final)
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred)
    })

# TUNING I FINALIZACJA
print("Optymalizacja Logistic Regression (GridSearch)...")
param_grid = {'C': [0.1, 1, 10, 100]}
grid = GridSearchCV(LogisticRegression(max_iter=1000), param_grid, cv=5, scoring='f1')
grid.fit(X_train_final, y_train)
best_model = grid.best_estimator_

# Zapis wykresu hiperparametrów
plt.figure(figsize=(8, 5))
plt.plot([str(x) for x in param_grid['C']], grid.cv_results_['mean_test_score'], marker='o')
plt.title('Tuning hiperparametrów (Logistic Regression + TF-IDF)')
plt.xlabel('Parametr C')
plt.ylabel('F1-Score')
plt.grid(True)
plt.savefig('hyperparameter_tuning.png')


y_pred_best = best_model.predict(X_test_final)

results.append({
    'Model': 'Logistic Regression (Tuned)',
    'Accuracy': accuracy_score(y_test, y_pred_best),
    'Precision': precision_score(y_test, y_pred_best),
    'Recall': recall_score(y_test, y_pred_best),
    'F1-Score': f1_score(y_test, y_pred_best)
})

# Zapis PEŁNEJ tabeli porównawczej
final_results_df = pd.DataFrame(results)
print("\nPełna tabela wyników:")
print(final_results_df)
final_results_df.to_csv('model_comparison.csv', index=False)

# Wykres porównawczy F1 dla wszystkich modeli
plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='F1-Score', data=final_results_df)
plt.title('Porównanie F1-Score wszystkich modeli')
plt.xticks(rotation=15)
plt.ylim(0.8, 1.0)
plt.savefig('model_comparison_f1.png')

# Macierz pomyłek i raport dla najlepszego
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.title('Confusion Matrix (Best Model: Tuned LR)')
plt.savefig('confusion_matrix_best.png')

print("\nRaport klasyfikacji (Best Model):")
print(classification_report(y_test, y_pred_best))

# Feature Importance
print("Analiza najważniejszych cech...")
feature_names = np.array(final_vectorizer.get_feature_names_out())
coefs = best_model.coef_.flatten()
sorted_indices = np.argsort(coefs)
top_spam_indices = sorted_indices[-20:]
plt.figure(figsize=(10, 8))
plt.barh(feature_names[top_spam_indices], coefs[top_spam_indices], color='red')
plt.title('Top 20 słów identyfikujących SPAM (TF-IDF)')
plt.tight_layout()
plt.savefig('feature_importance.png')

# Analiza błędów
print("Generowanie analizy błędów...")
df_test_res = df_test.copy()
df_test_res['predicted'] = y_pred_best
df_test_res[(df_test_res['label_num'] == 0) & (df_test_res['predicted'] == 1)].head(10).to_csv('error_analysis_FP.csv',
                                                                                               index=False)
df_test_res[(df_test_res['label_num'] == 1) & (df_test_res['predicted'] == 0)].head(10).to_csv('error_analysis_FN.csv',
                                                                                               index=False)

# Zapis plików
joblib.dump(best_model, 'spam_model.pkl')
joblib.dump(final_vectorizer, 'tfidf_vectorizer.pkl')
print("Gotowe. Tabela model_comparison.csv zawiera teraz wszystkie modele.")