# app/queue/redis_queue.py
import redis
import json
import uuid
import time
from typing import Optional, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RedisQueue:
    """
    Redis-based task queue for distributing ML inference tasks.
    Supports multiple models with separate queues.
    """

    def __init__(self, host='localhost', port=6379, db=0):
        """Initialize Redis connection"""
        try:
            self.redis = redis.Redis(
                host=host,
                port=port,
                db=db,
                decode_responses=True,
                socket_connect_timeout=5
            )
            # Test connection
            self.redis.ping()
            logger.info(f"✅ Connected to Redis at {host}:{port}")
        except redis.ConnectionError as e:
            logger.error(f"❌ Failed to connect to Redis: {e}")
            raise

        # Queue name prefixes
        self.pending_prefix = "ml:queue:pending"
        self.processing_prefix = "ml:queue:processing"
        self.results_prefix = "ml:result"
        self.stats_prefix = "ml:stats"

    def enqueue(self, model_name: str, input_data: Dict[str, Any]) -> str:
        """
        Add task to queue for a specific model.

        Args:
            model_name: Name of the model (finbert, mobilenet, ner, bart)
            input_data: Input data for the model

        Returns:
            task_id: Unique identifier for this task
        """
        task_id = str(uuid.uuid4())

        task = {
            "task_id": task_id,
            "model_name": model_name,
            "input_data": input_data,
            "status": "pending",
            "created_at": time.time()
        }

        # Add to model-specific queue
        queue_key = f"{self.pending_prefix}:{model_name}"
        self.redis.lpush(queue_key, json.dumps(task))

        # Update stats
        self._increment_stat(f"tasks_queued:{model_name}")

        logger.info(f"📥 Task {task_id[:8]} queued for model: {model_name}")
        return task_id

    def dequeue(self, model_name: str, timeout: int = 1) -> Optional[Dict[str, Any]]:
        """
        Get next task from queue for a specific model.

        Args:
            model_name: Name of the model
            timeout: Timeout in seconds for blocking pop

        Returns:
            Task dictionary or None if queue is empty
        """
        queue_key = f"{self.pending_prefix}:{model_name}"

        # Blocking pop with timeout
        result = self.redis.brpop(queue_key, timeout=timeout)

        if result:
            _, task_json = result
            task = json.loads(task_json)

            # Move to processing
            processing_key = f"{self.processing_prefix}:{task['task_id']}"
            self.redis.setex(processing_key, 300, task_json)  # 5 min TTL

            logger.info(f"📤 Task {task['task_id'][:8]} dequeued by worker")
            return task

        return None

    def store_result(self, task_id: str, result: Dict[str, Any], ttl: int = 3600):
        """
        Store prediction result.

        Args:
            task_id: Task identifier
            result: Prediction result
            ttl: Time to live in seconds (default 1 hour)
        """
        result_key = f"{self.results_prefix}:{task_id}"

        result_data = {
            "task_id": task_id,
            "status": "completed",
            "result": result,
            "completed_at": time.time()
        }

        self.redis.setex(result_key, ttl, json.dumps(result_data))

        # Remove from processing
        processing_key = f"{self.processing_prefix}:{task_id}"
        self.redis.delete(processing_key)

        # Update stats
        self._increment_stat(f"tasks_completed:{result.get('model', 'unknown')}")

        logger.info(f"✅ Result stored for task {task_id[:8]}")

    def get_result(self, task_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve result for a task.

        Args:
            task_id: Task identifier

        Returns:
            Result dictionary or None if not found
        """
        result_key = f"{self.results_prefix}:{task_id}"
        result_json = self.redis.get(result_key)

        if result_json:
            return json.loads(result_json)

        # Check if still processing
        processing_key = f"{self.processing_prefix}:{task_id}"
        if self.redis.exists(processing_key):
            return {
                "task_id": task_id,
                "status": "processing",
                "message": "Task is currently being processed"
            }

        return None

    def get_queue_stats(self) -> Dict[str, int]:
        """Get queue depth statistics for all models"""
        models = ["finbert", "mobilenet", "ner", "bart"]
        stats = {}

        for model in models:
            queue_key = f"{self.pending_prefix}:{model}"
            depth = self.redis.llen(queue_key)
            stats[model] = depth

        return stats

    def get_global_stats(self) -> Dict[str, Any]:
        """Get global statistics"""
        models = ["finbert", "mobilenet", "ner", "bart"]
        stats = {
            "queue_depths": self.get_queue_stats(),
            "tasks_queued": {},
            "tasks_completed": {}
        }

        for model in models:
            queued_key = f"{self.stats_prefix}:tasks_queued:{model}"
            completed_key = f"{self.stats_prefix}:tasks_completed:{model}"

            stats["tasks_queued"][model] = int(self.redis.get(queued_key) or 0)
            stats["tasks_completed"][model] = int(self.redis.get(completed_key) or 0)

        return stats

    def _increment_stat(self, stat_name: str):
        """Increment a statistic counter"""
        key = f"{self.stats_prefix}:{stat_name}"
        self.redis.incr(key)

    def clear_all(self):
        """Clear all queues and results (for testing)"""
        pattern = "ml:*"
        keys = self.redis.keys(pattern)
        if keys:
            self.redis.delete(*keys)
        logger.info("🗑️  Cleared all queues and results")


# Test code
if __name__ == "__main__":
    print("Testing Redis Queue...")

    queue = RedisQueue()

    # Test enqueue
    task_id = queue.enqueue("finbert", {"text": "Test message"})
    print(f"✅ Enqueued task: {task_id}")

    # Test dequeue
    task = queue.dequeue("finbert")
    print(f"✅ Dequeued task: {task}")

    # Test store result
    queue.store_result(task_id, {"sentiment": "positive", "confidence": 0.95})
    print(f"✅ Stored result")

    # Test get result
    result = queue.get_result(task_id)
    print(f"✅ Retrieved result: {result}")

    # Test stats
    stats = queue.get_global_stats()
    print(f"✅ Stats: {stats}")

    print("\n🎉 Redis Queue tests passed!")