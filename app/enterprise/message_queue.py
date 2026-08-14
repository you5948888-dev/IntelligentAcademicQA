"""企业级消息队列模块。

支持：
- 异步任务处理
- 事件驱动架构
- 消息确认机制
"""

import json
import time
import threading
from typing import Any, Dict, List, Optional, Callable
from queue import Queue, Empty
from dataclasses import dataclass
from enum import Enum

from ..core import get_logger

logger = get_logger(__name__)


class MessageType(str, Enum):
    """消息类型。"""
    TASK = "task"
    EVENT = "event"
    NOTIFICATION = "notification"


@dataclass
class Message:
    """消息。"""
    id: str
    type: MessageType
    topic: str
    payload: Dict[str, Any]
    timestamp: float = None
    retry_count: int = 0
    max_retries: int = 3
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type.value,
            "topic": self.topic,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "retry_count": self.retry_count,
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_json(cls, json_str: str) -> "Message":
        data = json.loads(json_str)
        return cls(
            id=data["id"],
            type=MessageType(data["type"]),
            topic=data["topic"],
            payload=data["payload"],
            timestamp=data.get("timestamp"),
            retry_count=data.get("retry_count", 0),
        )


class MessageQueue:
    """消息队列。
    
    内存实现，可替换为RabbitMQ/Kafka。
    """
    
    _instance: Optional["MessageQueue"] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        
        self._initialized = True
        self.logger = get_logger("message_queue")
        
        # 消息队列
        self.queues: Dict[str, Queue] = {}
        
        # 订阅者
        self.subscribers: Dict[str, List[Callable]] = {}
        
        # 统计
        self.stats = {
            "published": 0,
            "consumed": 0,
            "failed": 0,
            "retried": 0,
        }
        
        # 运行标志
        self.running = False
        self.workers: List[threading.Thread] = []
    
    def start(self, num_workers: int = 4) -> None:
        """启动消息队列。"""
        if self.running:
            return
        
        self.running = True
        
        # 启动工作线程
        for i in range(num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"mq-worker-{i}",
                daemon=True,
            )
            worker.start()
            self.workers.append(worker)
        
        self.logger.info(f"消息队列启动: {num_workers} workers")
    
    def stop(self) -> None:
        """停止消息队列。"""
        self.running = False
        
        # 等待工作线程结束
        for worker in self.workers:
            worker.join(timeout=5)
        
        self.workers.clear()
        self.logger.info("消息队列停止")
    
    def publish(
        self,
        topic: str,
        payload: Dict[str, Any],
        message_type: MessageType = MessageType.EVENT,
    ) -> str:
        """发布消息。"""
        import uuid
        
        message = Message(
            id=str(uuid.uuid4())[:8],
            type=message_type,
            topic=topic,
            payload=payload,
        )
        
        # 获取或创建队列
        if topic not in self.queues:
            self.queues[topic] = Queue()
        
        # 放入队列
        self.queues[topic].put(message)
        self.stats["published"] += 1
        
        self.logger.debug(f"发布消息: {topic} - {message.id}")
        return message.id
    
    def subscribe(self, topic: str, handler: Callable) -> None:
        """订阅主题。"""
        if topic not in self.subscribers:
            self.subscribers[topic] = []
        
        self.subscribers[topic].append(handler)
        self.logger.info(f"订阅主题: {topic}")
    
    def _worker_loop(self) -> None:
        """工作线程循环。"""
        while self.running:
            try:
                # 从所有队列中获取消息
                for topic, queue in list(self.queues.items()):
                    try:
                        message = queue.get_nowait()
                        self._process_message(topic, message)
                    except Empty:
                        continue
                
                time.sleep(0.01)  # 避免CPU空转
                
            except Exception as e:
                self.logger.error(f"工作线程异常: {e}")
    
    def _process_message(self, topic: str, message: Message) -> None:
        """处理消息。"""
        handlers = self.subscribers.get(topic, [])
        
        if not handlers:
            self.logger.debug(f"无订阅者: {topic}")
            return
        
        for handler in handlers:
            try:
                handler(message)
                self.stats["consumed"] += 1
            except Exception as e:
                self.logger.error(f"消息处理失败: {e}")
                self.stats["failed"] += 1
                
                # 重试
                if message.retry_count < message.max_retries:
                    message.retry_count += 1
                    self.queues[topic].put(message)
                    self.stats["retried"] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息。"""
        return {
            **self.stats,
            "queue_sizes": {
                topic: queue.qsize()
                for topic, queue in self.queues.items()
            },
            "subscriber_count": sum(
                len(handlers)
                for handlers in self.subscribers.values()
            ),
        }
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查。"""
        return {
            "status": "healthy" if self.running else "stopped",
            "stats": self.get_stats(),
        }


# 全局实例
message_queue = MessageQueue()


# 便捷函数
def publish_event(topic: str, payload: Dict[str, Any]) -> str:
    """发布事件。"""
    return message_queue.publish(topic, payload, MessageType.EVENT)


def publish_task(topic: str, payload: Dict[str, Any]) -> str:
    """发布任务。"""
    return message_queue.publish(topic, payload, MessageType.TASK)


def subscribe(topic: str, handler: Callable) -> None:
    """订阅主题。"""
    message_queue.subscribe(topic, handler)
