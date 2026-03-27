# app/models/bart.py
from transformers import BartForConditionalGeneration, BartTokenizer
import torch
from typing import Dict, Any
from .base import BaseModel


class BARTModel(BaseModel):
    """
    Text Summarization using BART.
    Generates concise summaries of long text.
    """

    def load_model(self):
        """Load BART model from HuggingFace"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Using smaller model for faster inference
        model_name = "facebook/bart-large-cnn"

        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        self.model = BartForConditionalGeneration.from_pretrained(model_name)

        # Move model to GPU
        self.model = self.model.to(self.device)
        self.model.eval()

    def preprocess(self, input_data: Dict[str, Any]):
        """Tokenize input text"""
        text = input_data.get("text", "")

        if not text:
            raise ValueError("Input 'text' is required")

        # BART can handle longer sequences
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,  # BART supports longer inputs
            padding=True
        )

        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return inputs

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary"""
        inputs = self.preprocess(input_data)

        # Get generation parameters
        max_length = input_data.get("max_length", 130)
        min_length = input_data.get("min_length", 30)

        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs["input_ids"],
                max_length=max_length,
                min_length=min_length,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True
            )

        return self.postprocess(summary_ids, input_data.get("text", ""))

    def postprocess(self, summary_ids: torch.Tensor, original_text: str) -> Dict[str, Any]:
        """Format summary output"""
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        # Calculate compression ratio
        original_length = len(original_text.split())
        summary_length = len(summary.split())
        compression_ratio = round(summary_length / original_length, 2) if original_length > 0 else 0

        return {
            "summary": summary,
            "original_length": original_length,
            "summary_length": summary_length,
            "compression_ratio": compression_ratio,
            "model": "BART"
        }