# app/models/finbert.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import Dict, Any
from .base import BaseModel


class FinBERTModel(BaseModel):
    """
    Financial Sentiment Analysis using FinBERT.
    Classifies text into: positive, negative, neutral
    """

    def load_model(self):
        """Load FinBERT model from HuggingFace"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_name = "ProsusAI/finbert"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

        # Move model to GPU if available
        self.model = self.model.to(self.device)
        self.model.eval()

        self.labels = ["positive", "negative", "neutral"]

    def preprocess(self, input_data: Dict[str, Any]):
        """Tokenize input text"""
        text = input_data.get("text", "")

        if not text:
            raise ValueError("Input 'text' is required")

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        # Move inputs to same device as model
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return inputs

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run sentiment prediction"""
        inputs = self.preprocess(input_data)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)

        return self.postprocess(probs)

    def postprocess(self, probs: torch.Tensor) -> Dict[str, Any]:
        """Format prediction output"""
        # Get prediction
        confidence, pred_idx = torch.max(probs, dim=1)
        sentiment = self.labels[pred_idx.item()]

        # Get all probabilities
        all_probs = {
            label: round(prob.item(), 4)
            for label, prob in zip(self.labels, probs[0])
        }

        return {
            "sentiment": sentiment,
            "confidence": round(confidence.item(), 4),
            "probabilities": all_probs,
            "model": "FinBERT"
        }


# Test code (optional - for standalone testing)
if __name__ == "__main__":
    import sys
    import os

    # Add parent directory to path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

    from app.models.finbert import FinBERTModel

    print("Testing FinBERT Model...")
    model = FinBERTModel()

    test_inputs = [
        {"text": "Stocks are rallying on positive earnings reports"},
        {"text": "Company faces bankruptcy amid declining sales"},
        {"text": "Market remains stable with no major changes"}
    ]

    for inp in test_inputs:
        result = model.predict(inp)
        print(f"\nText: {inp['text']}")
        print(f"Result: {result}")