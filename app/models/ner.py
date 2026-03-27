# app/models/ner.py
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch
from typing import Dict, Any, List
from .base import BaseModel


class NERModel(BaseModel):
    """
    Named Entity Recognition using BERT.
    Extracts entities: PERSON, ORGANIZATION, LOCATION, etc.
    """

    def load_model(self):
        """Load BERT-NER model from HuggingFace"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_name = "dslim/bert-base-NER"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name)

        # Move model to GPU
        self.model = self.model.to(self.device)
        self.model.eval()

        # NER labels (from model config)
        self.id2label = self.model.config.id2label

    def preprocess(self, input_data: Dict[str, Any]):
        """Tokenize input text"""
        text = input_data.get("text", "")

        if not text:
            raise ValueError("Input 'text' is required")

        # Tokenize with offset mapping to track word positions
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
            return_offsets_mapping=True
        )

        # Move to device (except offset_mapping which isn't a tensor input)
        offset_mapping = inputs.pop("offset_mapping")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        return inputs, offset_mapping, text

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract named entities from text"""
        inputs, offset_mapping, text = self.preprocess(input_data)

        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=2)

        return self.postprocess(predictions, offset_mapping, text)

    def postprocess(self, predictions: torch.Tensor, offset_mapping, text: str) -> Dict[str, Any]:
        """Format NER output with entity positions"""
        pred_labels = predictions[0].cpu().numpy()
        offsets = offset_mapping[0].cpu().numpy()

        entities = []
        current_entity = None

        for idx, (label_id, (start, end)) in enumerate(zip(pred_labels, offsets)):
            # Skip special tokens (offset = (0, 0))
            if start == end:
                continue

            label = self.id2label[label_id]

            # Skip 'O' (Outside) labels
            if label == "O":
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
                continue

            # Parse B-/I- prefix (Beginning/Inside of entity)
            if label.startswith("B-"):
                # Save previous entity if exists
                if current_entity:
                    entities.append(current_entity)

                # Start new entity
                entity_type = label[2:]  # Remove "B-" prefix
                current_entity = {
                    "text": text[start:end],
                    "type": entity_type,
                    "start": int(start),
                    "end": int(end),
                    "confidence": 0.9  # Could calculate from logits
                }

            elif label.startswith("I-") and current_entity:
                # Continue current entity
                current_entity["text"] = text[current_entity["start"]:end]
                current_entity["end"] = int(end)

        # Add last entity if exists
        if current_entity:
            entities.append(current_entity)

        # Remove duplicate entities (same span)
        unique_entities = []
        seen_spans = set()
        for entity in entities:
            span = (entity["start"], entity["end"])
            if span not in seen_spans:
                unique_entities.append(entity)
                seen_spans.add(span)

        return {
            "text": text,
            "entities": unique_entities,
            "entity_count": len(unique_entities),
            "model": "BERT-NER"
        }