# FAQ Chatbot (Task 2)

This project implements a simple FAQ chatbot that:

- Loads a set of FAQs (questions and answers)
- Preprocesses text with NLTK (tokenization, cleaning, stemming)
- Matches user questions to the most similar FAQ using TF-IDF + cosine similarity
- Returns the best answer
- Includes both CLI interaction and an optional Streamlit chat UI

## Project Structure

```text
Chatbot for FAQs/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── faqs.json
└── src/
    ├── chatbot.py
    └── preprocess.py
```

## Setup

1. Create and activate a virtual environment (recommended)
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run in Terminal (CLI)

```bash
python src/chatbot.py
```

Type your questions. Use `exit` or `quit` to stop.

## Run Optional Chat UI (Streamlit)

```bash
streamlit run app.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

## Customize

- Replace `data/faqs.json` with your own FAQ dataset
- Tune confidence threshold in `FAQChatbot(..., min_confidence=0.15)` in `src/chatbot.py`
- Extend preprocessing in `src/preprocess.py`

## How Matching Works

1. Preprocess each FAQ question and user question
2. Convert questions into TF-IDF vectors
3. Compute cosine similarity between user question and all FAQs
4. Select answer from FAQ with highest similarity
