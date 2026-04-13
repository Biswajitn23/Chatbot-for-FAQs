# FAQ Chatbot

This project implements an intelligent FAQ chatbot that:

- Loads a set of FAQs (questions and answers)
- Preprocesses text with NLTK (tokenization, cleaning, stemming)
- Matches user questions to the most similar FAQ using TF-IDF + cosine similarity
- Maintains conversation memory across multiple turns
- Suggests related follow-up questions based on semantic similarity
- Adapts confidence thresholds based on conversation context
- Refines answers to avoid repetition in multi-turn conversations
- Returns the best answer with confidence scoring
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

1. **Text Preprocessing** - Each FAQ question and user input is preprocessed using NLTK (lowercasing, removing punctuation, tokenization, stemming)
2. **TF-IDF Vectorization** - Questions are converted into TF-IDF vectors for numerical comparison
3. **Cosine Similarity Matching** - User question is compared against all FAQ vectors to find the best match
4. **Conversation Context** - Previous messages in the conversation are used to enhance matching for follow-up questions
5. **Adaptive Confidence** - Confidence threshold is lowered if related topics were discussed earlier
6. **Answer Refinement** - Repeated information is removed in follow-up answers to keep responses concise
7. **Related Suggestions** - The chatbot suggests up to 2 semantically similar questions the user might ask next

## Advanced Features

### Conversation Memory
The chatbot maintains a conversation history to understand context. Follow-up questions like "How do I fix it?" are answered in relation to previous questions like "Why is my hub offline?"

### Related Question Suggestions
After each answer, the chatbot suggests 2 related questions based on semantic similarity, helping users discover related FAQs.

### Adaptive Confidence Scoring
The confidence threshold adapts based on conversation flow:
- Initial questions require high similarity (0.15 threshold)
- Follow-up questions in the same topic use lower threshold (0.12) for better recall

### Answer Refinement
Repeated answers to the same topic are automatically shortened:
- First answer: Full explanation with all details
- Follow-up answers: Condensed version to avoid redundancy
