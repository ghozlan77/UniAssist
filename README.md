# UniAssist

UniAssist is a beginner-friendly university information chatbot built with Python and Streamlit. It uses NLTK preprocessing and TF-IDF features with Naive Bayes and Support Vector Machine (SVM) intent classifiers. All university names, offices, policies, and dates in the sample dataset are fictional.

## What it can answer

- Greetings and farewells
- Admission and applications
- Course registration
- Academic programs and courses
- Exams and schedules
- Tuition fees and scholarships
- Campus facilities
- Student support and services

Questions outside these topics receive a polite fallback. UniAssist is a demonstration and should not be used as an official source for real university policies.

## Technologies

- Python
- Streamlit for the direct user interface
- NLTK for normalization, tokenization, stop-word removal, and lemmatization
- Scikit-learn for TF-IDF, Multinomial Naive Bayes, SVM, splitting, and metrics
- JSON for intent examples and responses
- Pandas, NumPy, and Matplotlib for evaluation artifacts

## Project structure

```text
university-chatbot/
├── data/
│   └── intents.json
├── models/                         # Created when training
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── train.py
│   ├── evaluation.py
│   └── chatbot.py
├── app.py
├── requirements.txt
└── README.md
```

Training creates the classifier, TF-IDF vectorizer, model metadata, comparison CSV, JSON metrics, and confusion-matrix PNG in `models/`.

## Installation on Windows

Open PowerShell in the project folder:

```powershell
cd D:\university-chatbot
```

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation for this session, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install the requirements:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On the first run, preprocessing tries to download the NLTK `stopwords` and `wordnet` resources. NLTK tokenization and WordNet lemmatization are used when those corpora are available. If downloads are unavailable, it logs a warning and uses a small built-in English stop-word list and lightweight noun lemmatization so training and the chatbot can still run offline.

## Train and evaluate

From the project folder with the virtual environment activated:

```powershell
python -m src.train
```

Training uses a stratified 75/25 train/test split. The TF-IDF vectorizer is fitted only on the training partition and the same features are used to compare both classifiers. The model with the highest weighted F1-score (then accuracy as a tie-breaker) is selected. After evaluation, that model and a fresh vectorizer are refitted on all examples for the chatbot.

Check `models/evaluation.json` and `models/model_comparison.csv` for accuracy, weighted precision, weighted recall, weighted F1, and per-intent results. `models/confusion_matrix.png` visualizes held-out predictions of the selected model.

## Run the Streamlit app

```powershell
python -m streamlit run app.py
```

Streamlit opens the UniAssist chat interface in your browser. The app expects the model artifacts from the training command; it gives an explicit message if they are missing.

## Test the chatbot

Try questions such as:

- “How do I apply to Northbridge University?”
- “When can I register for classes?”
- “What computer science programs are available?”
- “Where can I find the exam timetable?”
- “Does the university offer merit scholarships?”
- “Is there a health clinic on campus?”
- “How do I contact an academic adviser?”
- “Tell me a joke.” (should receive a polite fallback)

For a quick command-line check after training:

```powershell
python -c "from src.chatbot import UniAssistChatbot; bot = UniAssistChatbot(); print(bot.get_response('When does registration open?'))"
```

The confidence threshold is stored in `models/model_metadata.json` and defaults to `0.20`.
