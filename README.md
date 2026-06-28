# 🤖 CodeAlpha FAQ Chatbot

An AI-powered FAQ Chatbot built using Python, Streamlit, and Natural Language Processing (NLP).

## 🚀 Features

- AI-powered FAQ matching
- TF-IDF Vectorization
- Cosine Similarity
- Interactive Streamlit UI
- CSV-based knowledge base
- Handles unknown questions gracefully

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- NLP
- TF-IDF
- Cosine Similarity

## 📂 Project Structure

```
CodeAlpha_FAQ_chatbot/
│
├── app.py
├── faq.csv
├── requirements.txt
├── README.md
└── venv/
```

## ▶️ How to Run

1. Clone the repository

```
git clone <repository-url>
```

2. Create virtual environment

```
python -m venv venv
```

3. Activate virtual environment

Windows:

```
.\venv\Scripts\Activate.ps1
```

4. Install dependencies

```
pip install -r requirements.txt
```

5. Run the application

```
streamlit run app.py
```

## 📸 Output

The chatbot accepts user questions, compares them with stored FAQs using NLP, and returns the most relevant answer.

---

Developed as part of the **CodeAlpha Internship Program**.