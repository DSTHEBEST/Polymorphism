# app/models/mobilenet.py
from torchvision import models, transforms
from PIL import Image
import torch
import requests
from io import BytesIO
from typing import Dict, Any
import json
from .base import BaseModel


class MobileNetModel(BaseModel):
    """
    Image Classification using MobileNetV2.
    Classifies images into 1000 ImageNet categories.
    """

    def load_model(self):
        """Load pre-trained MobileNetV2"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load pre-trained MobileNetV2
        self.model = models.mobilenet_v2(pretrained=True)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Image preprocessing pipeline
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Load ImageNet class labels
        self.labels = self._load_imagenet_labels()

    def _load_imagenet_labels(self):
        """Load ImageNet class names"""
        # Download labels from a reliable source
        url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
        try:
            response = requests.get(url, timeout=5)
            labels = json.loads(response.text)
            return labels
        except:
            # Fallback to generic labels
            return [f"class_{i}" for i in range(1000)]

    def preprocess(self, input_data: Dict[str, Any]):
        """Download and preprocess image"""
        image_url = input_data.get("image_url")

        if not image_url:
            raise ValueError("Input 'image_url' is required")

        # Download image
        try:
            response = requests.get(image_url, timeout=10)
            image = Image.open(BytesIO(response.content)).convert("RGB")
        except Exception as e:
            raise ValueError(f"Failed to load image: {str(e)}")

        # Apply transformations
        image_tensor = self.transform(image).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        return image_tensor

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run image classification"""
        image_tensor = self.preprocess(input_data)

        with torch.no_grad():
            outputs = self.model(image_tensor)
            probs = torch.softmax(outputs, dim=1)

        return self.postprocess(probs)

    def postprocess(self, probs: torch.Tensor) -> Dict[str, Any]:
        """Format prediction output with top-5 predictions"""
        # Get top 5 predictions
        top5_prob, top5_idx = torch.topk(probs, 5)

        predictions = [
            {
                "class": self.labels[idx.item()],
                "confidence": round(prob.item(), 4)
            }
            for prob, idx in zip(top5_prob[0], top5_idx[0])
        ]

        return {
            "top_prediction": predictions[0]["class"],
            "confidence": predictions[0]["confidence"],
            "top_5_predictions": predictions,
            "model": "MobileNetV2"
        }


# Test code
if __name__ == "__main__":
    model = MobileNetModel()

    # Test with a sample image
    test_input = {
        "image_url": "https://images.unsplash.com/photo-1543466835-00a7907e9de1?w=400"
    }

    result = model.predict(test_input)
    print(f"Result: {result}")