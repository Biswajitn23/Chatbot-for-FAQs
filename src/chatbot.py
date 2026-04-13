import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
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
        self.answered_indices = set()
        self.conversation_keywords = []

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

    def get_related_questions(self, current_idx: int, top_n: int = 2) -> List[str]:
        """Suggest related follow-up questions based on semantic similarity."""
        if current_idx >= self.question_vectors.shape[0]:
            return []
        current_vec = self.question_vectors.getrow(current_idx)
        similarities = cosine_similarity(current_vec, self.question_vectors)[0]
        related_indices = np.argsort(-similarities)[1:1+top_n]
        return [self.faqs[i]["question"] for i in related_indices if i not in self.answered_indices]

    def get_adaptive_confidence(self, base_score: float, conversation_keywords: List[str]) -> float:
        """Lower confidence threshold if related topic was already discussed."""
        if not conversation_keywords:
            return self.min_confidence
        return max(self.min_confidence * 0.8, self.min_confidence)

    def refine_answer(self, answer: str, conversation_keywords: List[str]) -> str:
        """Shorten answer if related info was already provided."""
        if not conversation_keywords:
            return answer
        lines = answer.split("\n")
        if len(lines) > 1:
            return lines[0]
        return answer

    def get_response(self, user_question: str, conversation_context: str = "") -> Tuple[str, List[str]]:
        if self._is_greeting(user_question):
            return "Hi! Ask me any product or support FAQ and I will help you.", []

        enriched_question = user_question
        if conversation_context:
            enriched_question = f"{user_question} {conversation_context}"

        best_match, score = self.find_best_match(enriched_question)
        best_idx = self.faqs.index(best_match)
        
        adaptive_threshold = self.get_adaptive_confidence(score, self.conversation_keywords)
        
        if score < adaptive_threshold:
            return (
                "I could not find a confident FAQ match for that question. "
                "Please rephrase your question or contact support."
            ), []
        
        refined_answer = self.refine_answer(best_match['answer'], self.conversation_keywords)
        base_response = f"{refined_answer}\n\n(match score: {score:.2f})"
        
        self.answered_indices.add(best_idx)
        self.conversation_keywords.extend(preprocess_text(user_question).split())
        
        related = self.get_related_questions(best_idx)
        
        return base_response, related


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
