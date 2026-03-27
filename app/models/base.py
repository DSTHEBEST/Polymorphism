# app/models/base.py
from abc import ABC, abstractmethod
from typing import Dict, Any
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """
    Base class for all ML models in the platform.
    Enforces consistent interface across different model types.
    """

    def __init__(self):
        self.model = None
        self.device = None
        logger.info(f"Initializing {self.__class__.__name__}...")
        start_time = time.time()
        self.load_model()
        load_time = time.time() - start_time
        logger.info(f"{self.__class__.__name__} loaded in {load_time:.2f}s")

    @abstractmethod
    def load_model(self):
        """Load the model into memory and set device (CPU/GPU)"""
        pass

    @abstractmethod
    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run inference on input data.

        Args:
            input_data: Dictionary containing model-specific input

        Returns:
            Dictionary containing prediction results
        """
        pass

    @abstractmethod
    def preprocess(self, input_data: Dict[str, Any]) -> Any:
        """Preprocess input data before inference"""
        pass

    @abstractmethod
    def postprocess(self, model_output: Any) -> Dict[str, Any]:
        """Format model output into standardized response"""
        pass

    def get_model_info(self) -> Dict[str, str]:
        """Return model metadata"""
        return {
            "name": self.__class__.__name__,
            "device": str(self.device) if self.device else "N/A"
        }