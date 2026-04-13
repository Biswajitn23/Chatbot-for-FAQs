import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from .preprocess import preprocess_text
except ImportError:
    from preprocess import preprocess_text


class FAQChatbot:
    def __init__(self, faq_path: str, min_confidence: float = 0.15) -> None:
        self.faq_path = Path(faq_path)
        self.min_confidence = min_confidence
        self.faqs = self._load_faqs()
        self.vectorizer = TfidfVectorizer()
        self.questions_clean = [preprocess_text(item["question"]) for item in self.faqs]
        self.question_vectors = self.vectorizer.fit_transform(self.questions_clean)

    def _is_greeting(self, user_question: str) -> bool:
        normalized = re.sub(r"[^a-z\s]", "", user_question.lower()).strip()
        normalized = re.sub(r"\s+", " ", normalized)
        if not normalized:
            return False

        greeting_tokens = {"hi", "hii", "hiii", "hello", "hey", "yo", "hola"}
        greeting_phrases = {
            "good morning",
            "good afternoon",
            "good evening",
            "hey there",
            "hello there",
        }
        return normalized in greeting_tokens or normalized in greeting_phrases

    def _load_faqs(self) -> List[Dict[str, Any]]:
        with self.faq_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def find_best_match(self, user_question: str) -> Tuple[Dict[str, Any], float]:
        user_clean = preprocess_text(user_question)
        user_vec = self.vectorizer.transform([user_clean])
        similarities = cosine_similarity(user_vec, self.question_vectors)[0]
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])
        return self.faqs[best_idx], best_score

    def get_response(self, user_question: str) -> str:
        if self._is_greeting(user_question):
            return "Hi! Ask me any product or support FAQ and I will help you."

        best_match, score = self.find_best_match(user_question)
        if score < self.min_confidence:
            return (
                "I could not find a confident FAQ match for that question. "
                "Please rephrase your question or contact support."
            )
        return f"{best_match['answer']}\n\n(match score: {score:.2f})"


def run_cli() -> None:
    base_dir = Path(__file__).resolve().parents[1]
    faq_file = base_dir / "data" / "faqs.json"
    bot = FAQChatbot(str(faq_file))

    print("FAQ Chatbot is ready. Type 'exit' to quit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Bot: Goodbye!")
            break
        if not user_input:
            print("Bot: Please type a question.")
            continue

        response = bot.get_response(user_input)
        print(f"Bot: {response}")


if __name__ == "__main__":
    run_cli()
