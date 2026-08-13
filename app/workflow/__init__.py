"""工作流模块。

提供工作流编排功能：
- 工作流定义
- 节点管理
- 执行引擎
"""

from abc import ABC, abstractmethod
from typing import Optional, Any, Dict, List, Callable
from enum import Enum
from dataclasses import dataclass, field

from ..core import get_logger, ExceptionFactory, ErrorCode

logger = get_logger(__name__)


class NodeType(str, Enum):
    """节点类型枚举。"""
    START = "start"
    END = "end"
    PROCESS = "process"
    CONDITION = "condition"
    PARALLEL = "parallel"


@dataclass
class NodeResult:
    """节点执行结果。"""
    node_id: str
    status: str  # success, error, skip
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class BaseNode(ABC):
    """节点基类。"""
    
    def __init__(self, node_id: str, node_type: NodeType):
        """初始化节点。
        
        Args:
            node_id: 节点ID
            node_type: 节点类型
        """
        self.node_id = node_id
        self.node_type = node_type
        self.logger = get_logger(f"node.{node_id}")
    
    @abstractmethod
    def execute(self, context: Dict[str, Any]) -> NodeResult:
        """执行节点。
        
        Args:
            context: 执行上下文
            
        Returns:
            节点执行结果
        """
        pass


class ProcessNode(BaseNode):
    """处理节点。"""
    
    def __init__(self, node_id: str, processor: Callable[[Dict[str, Any]], Dict[str, Any]]):
        """初始化处理节点。
        
        Args:
            node_id: 节点ID
            processor: 处理函数
        """
        super().__init__(node_id, NodeType.PROCESS)
        self.processor = processor
    
    def execute(self, context: Dict[str, Any]) -> NodeResult:
        """执行处理。"""
        try:
            result = self.processor(context)
            return NodeResult(
                node_id=self.node_id,
                status="success",
                data=result,
            )
        except Exception as e:
            self.logger.error(f"节点执行失败: {e}")
            return NodeResult(
                node_id=self.node_id,
                status="error",
                error=str(e),
            )


class ConditionNode(BaseNode):
    """条件节点。"""
    
    def __init__(
        self,
        node_id: str,
        condition: Callable[[Dict[str, Any]], bool],
        true_node_id: str,
        false_node_id: str,
    ):
        """初始化条件节点。
        
        Args:
            node_id: 节点ID
            condition: 条件函数
            true_node_id: 条件为真时的下一个节点
            false_node_id: 条件为假时的下一个节点
        """
        super().__init__(node_id, NodeType.CONDITION)
        self.condition = condition
        self.true_node_id = true_node_id
        self.false_node_id = false_node_id
    
    def execute(self, context: Dict[str, Any]) -> NodeResult:
        """执行条件判断。"""
        try:
            result = self.condition(context)
            next_node = self.true_node_id if result else self.false_node_id
            return NodeResult(
                node_id=self.node_id,
                status="success",
                data={"next_node": next_node, "condition_result": result},
            )
        except Exception as e:
            self.logger.error(f"条件判断失败: {e}")
            return NodeResult(
                node_id=self.node_id,
                status="error",
                error=str(e),
            )


class Workflow:
    """工作流类。
    
    使用示例：
        # 创建工作流
        workflow = Workflow("my_workflow")
        
        # 添加节点
        workflow.add_node(ProcessNode("process1", my_processor))
        workflow.add_node(ConditionNode("check", my_condition, "process2", "end"))
        
        # 设置起始节点
        workflow.set_start_node("process1")
        
        # 执行工作流
        result = workflow.execute({"input": "data"})
    """
    
    def __init__(self, name: str):
        """初始化工作流。
        
        Args:
            name: 工作流名称
        """
        self.name = name
        self.nodes: Dict[str, BaseNode] = {}
        self.start_node_id: Optional[str] = None
        self.end_node_ids: List[str] = []
        self.logger = get_logger(f"workflow.{name}")
    
    def add_node(self, node: BaseNode) -> None:
        """添加节点。
        
        Args:
            node: 节点实例
        """
        self.nodes[node.node_id] = node
        self.logger.info(f"添加节点: {node.node_id}")
    
    def set_start_node(self, node_id: str) -> None:
        """设置起始节点。
        
        Args:
            node_id: 起始节点ID
        """
        if node_id not in self.nodes:
            raise ExceptionFactory.validation(f"节点不存在: {node_id}")
        self.start_node_id = node_id
    
    def add_end_node(self, node_id: str) -> None:
        """添加结束节点。
        
        Args:
            node_id: 结束节点ID
        """
        if node_id not in self.nodes:
            raise ExceptionFactory.validation(f"节点不存在: {node_id}")
        self.end_node_ids.append(node_id)
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """执行工作流。
        
        Args:
            context: 执行上下文
            
        Returns:
            执行结果
        """
        if not self.start_node_id:
            raise ExceptionFactory.validation("未设置起始节点")
        
        self.logger.info(f"开始执行工作流: {self.name}")
        
        current_node_id = self.start_node_id
        results: List[NodeResult] = []
        
        while current_node_id:
            # 检查是否到达结束节点
            if current_node_id in self.end_node_ids:
                self.logger.info(f"到达结束节点: {current_node_id}")
                break
            
            # 获取当前节点
            node = self.nodes.get(current_node_id)
            if node is None:
                raise ExceptionFactory.not_found(f"节点不存在: {current_node_id}")
            
            # 执行节点
            self.logger.info(f"执行节点: {current_node_id}")
            result = node.execute(context)
            results.append(result)
            
            # 处理执行结果
            if result.status == "error":
                self.logger.error(f"节点执行失败: {current_node_id}, 错误: {result.error}")
                break
            
            # 更新上下文
            context.update(result.data)
            
            # 确定下一个节点
            if node.node_type == NodeType.CONDITION:
                current_node_id = result.data.get("next_node")
            else:
                # 默认顺序执行（需要在节点中指定next_node）
                current_node_id = result.data.get("next_node")
            
            if current_node_id and current_node_id not in self.nodes:
                self.logger.warning(f"下一个节点不存在: {current_node_id}，结束执行")
                break
        
        self.logger.info(f"工作流执行完成: {self.name}")
        
        return {
            "workflow": self.name,
            "results": [vars(r) for r in results],
            "context": context,
        }


class WorkflowEngine:
    """工作流引擎。
    
    使用示例：
        # 初始化引擎
        engine = WorkflowEngine()
        
        # 注册工作流
        engine.register_workflow(my_workflow)
        
        # 执行工作流
        result = engine.execute("my_workflow", {"input": "data"})
    """
    
    _instance: Optional["WorkflowEngine"] = None
    _workflows: Dict[str, Workflow] = {}
    
    def __new__(cls):
        """单例模式。"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def register_workflow(cls, workflow: Workflow) -> None:
        """注册工作流。
        
        Args:
            workflow: 工作流实例
        """
        cls._workflows[workflow.name] = workflow
        logger.info(f"注册工作流: {workflow.name}")
    
    @classmethod
    def execute(cls, workflow_name: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """执行工作流。
        
        Args:
            workflow_name: 工作流名称
            context: 执行上下文
            
        Returns:
            执行结果
        """
        workflow = cls._workflows.get(workflow_name)
        if workflow is None:
            raise ExceptionFactory.not_found(f"工作流不存在: {workflow_name}")
        
        return workflow.execute(context)
    
    @classmethod
    def get_workflow(cls, workflow_name: str) -> Optional[Workflow]:
        """获取工作流。
        
        Args:
            workflow_name: 工作流名称
            
        Returns:
            工作流实例
        """
        return cls._workflows.get(workflow_name)
    
    @classmethod
    def list_workflows(cls) -> List[str]:
        """列出所有工作流。"""
        return list(cls._workflows.keys())


# 便捷函数
def get_workflow_engine() -> WorkflowEngine:
    """获取工作流引擎。"""
    return WorkflowEngine()
