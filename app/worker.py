# app/worker.py
"""
Worker process that pulls tasks from Redis queue and runs ML models.
Multiple workers can run simultaneously for horizontal scaling.
"""

import time
import logging
import signal
import sys
from typing import Dict, Any

from queuetests.redis_queue import RedisQueue
from models.finbert import FinBERTModel
from models.mobilenet import MobileNetModel
from models.ner import NERModel
from models.bart import BARTModel

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelWorker:
    """Worker that processes tasks for a specific model"""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.queue = RedisQueue()
        self.model = None
        self.running = True

        # Setup graceful shutdown
        signal.signal(signal.SIGINT, self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)

        logger.info(f"🚀 Initializing worker for model: {model_name}")
        self._load_model()

    def _load_model(self):
        """Load the appropriate ML model"""
        model_map = {
            "finbert": FinBERTModel,
            "mobilenet": MobileNetModel,
            "ner": NERModel,
            "bart": BARTModel
        }

        if self.model_name not in model_map:
            raise ValueError(f"Unknown model: {self.model_name}")

        model_class = model_map[self.model_name]
        self.model = model_class()
        logger.info(f"✅ Model {self.model_name} loaded successfully")

    def _shutdown(self, signum, frame):
        """Graceful shutdown handler"""
        logger.info(f"🛑 Shutdown signal received, stopping worker...")
        self.running = False

    def start(self):
        """Start processing tasks from queue"""
        logger.info(f"👷 Worker started for model: {self.model_name}")
        logger.info(f"📡 Waiting for tasks...")

        consecutive_empty = 0

        while self.running:
            try:
                # Get task from queue (blocking with 1 sec timeout)
                task = self.queue.dequeue(self.model_name, timeout=1)

                if task:
                    consecutive_empty = 0
                    self._process_task(task)
                else:
                    consecutive_empty += 1
                    # Log every 30 seconds when idle
                    if consecutive_empty % 30 == 0:
                        logger.info(f"💤 Idle - waiting for {self.model_name} tasks...")

            except KeyboardInterrupt:
                logger.info("🛑 Keyboard interrupt received")
                break
            except Exception as e:
                logger.error(f"❌ Error in worker loop: {str(e)}", exc_info=True)
                time.sleep(1)  # Prevent tight loop on persistent errors

        logger.info(f"👋 Worker for {self.model_name} stopped")

    def _process_task(self, task: Dict[str, Any]):
        """Process a single task"""
        task_id = task['task_id']
        input_data = task['input_data']

        logger.info(f"⚙️  Processing task {task_id[:8]}... (model: {self.model_name})")

        start_time = time.time()

        try:
            # Run model inference
            result = self.model.predict(input_data)

            # Calculate inference time
            inference_time = time.time() - start_time
            result['inference_time_ms'] = round(inference_time * 1000, 2)

            # Store result in Redis
            self.queue.store_result(task_id, result)

            logger.info(
                f"✅ Task {task_id[:8]} completed in {inference_time:.2f}s "
                f"(model: {self.model_name})"
            )

        except Exception as e:
            # Store error as result
            error_result = {
                "error": str(e),
                "model": self.model_name,
                "status": "failed"
            }
            self.queue.store_result(task_id, error_result)
            logger.error(f"❌ Task {task_id[:8]} failed: {str(e)}")


def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print("Usage: python worker.py <model_name>")
        print("Available models: finbert, mobilenet, ner, bart")
        sys.exit(1)

    model_name = sys.argv[1].lower()

    valid_models = ["finbert", "mobilenet", "ner", "bart"]
    if model_name not in valid_models:
        print(f"Error: Invalid model '{model_name}'")
        print(f"Available models: {', '.join(valid_models)}")
        sys.exit(1)

    try:
        worker = ModelWorker(model_name)
        worker.start()
    except KeyboardInterrupt:
        logger.info("👋 Worker stopped by user")
    except Exception as e:
        logger.error(f"❌ Worker crashed: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()