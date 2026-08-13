"""Function Calling Agent。

实现基于Function Calling的智能体：
- 动态工具选择
- 工具调用执行
- 结果综合生成
"""

import json
from typing import Any, Dict, List, Optional

from ..core import get_logger, ExceptionFactory, LLMFactory
from ..tools.base import ToolRegistry, BaseTool

logger = get_logger(__name__)


class FunctionCallingAgent:
    """Function Calling智能体。
    
    使用示例：
        agent = FunctionCallingAgent()
        result = agent.run("人工智能专业毕业学分是多少？")
    """
    
    def __init__(self):
        """初始化智能体。"""
        self.logger = get_logger("agent.function_calling")
        self.llm = None
    
    def _get_llm(self):
        """获取LLM实例。"""
        if self.llm is None:
            self.llm = LLMFactory.get_llm()
        return self.llm
    
    def run(
        self,
        query: str,
        history: List[Dict] = None,
        max_tool_calls: int = 5
    ) -> Dict[str, Any]:
        """执行Function Calling流程。
        
        Args:
            query: 用户问题
            history: 对话历史
            max_tool_calls: 最大工具调用次数
            
        Returns:
            执行结果
        """
        self.logger.info(f"开始处理: {query[:50]}...")
        
        # 获取工具schemas
        tools = ToolRegistry.get_schemas()
        if not tools:
            self.logger.warning("没有注册工具，使用普通模式")
            return self._simple_generate(query, history)
        
        # 构建消息
        messages = self._build_messages(query, history)
        
        # 执行工具调用循环
        tool_calls_history = []
        current_messages = messages.copy()
        
        for i in range(max_tool_calls):
            # 调用LLM
            response = self._call_llm_with_tools(current_messages, tools)
            
            # 检查是否有工具调用
            if not response.get("tool_calls"):
                # 没有工具调用，返回最终答案
                return {
                    "answer": response.get("content", ""),
                    "tool_calls": tool_calls_history,
                    "mode": "function_calling"
                }
            
            # 执行工具调用
            for tool_call in response["tool_calls"]:
                tool_name = tool_call["function"]["name"]
                tool_args = json.loads(tool_call["function"]["arguments"])
                
                self.logger.info(f"调用工具: {tool_name}, 参数: {tool_args}")
                
                # 执行工具
                try:
                    tool_result = ToolRegistry.execute_tool(tool_name, **tool_args)
                except Exception as e:
                    tool_result = f"工具执行失败: {str(e)}"
                    self.logger.error(f"工具执行失败: {e}")
                
                # 记录工具调用
                tool_calls_history.append({
                    "tool": tool_name,
                    "args": tool_args,
                    "result": tool_result[:200] + "..." if len(tool_result) > 200 else tool_result
                })
                
                # 添加工具结果到消息
                current_messages.append({
                    "role": "assistant",
                    "tool_calls": [tool_call]
                })
                current_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": tool_result
                })
        
        # 达到最大调用次数，生成最终答案
        final_response = self._call_llm(current_messages)
        
        return {
            "answer": final_response.get("content", ""),
            "tool_calls": tool_calls_history,
            "mode": "function_calling"
        }
    
    def _build_messages(self, query: str, history: List[Dict] = None) -> List[Dict]:
        """构建消息列表。"""
        messages = [
            {
                "role": "system",
                "content": """你是一个智能学业问答助手。你可以使用提供的工具来回答用户的问题。

使用工具的原则：
1. 当需要查询专业信息时，使用 get_major_info 工具
2. 当需要检索知识库时，使用 search_knowledge_base 工具
3. 当需要计算学分时，使用 calculate_credits 工具
4. 尽量使用工具获取准确信息，而不是猜测

请用中文回答。"""
            }
        ]
        
        # 添加历史消息
        if history:
            for msg in history[-6:]:  # 最近3轮
                messages.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", "")
                })
        
        # 添加当前问题
        messages.append({"role": "user", "content": query})
        
        return messages
    
    def _call_llm_with_tools(self, messages: List[Dict], tools: List[Dict]) -> Dict:
        """调用LLM（带工具）。"""
        llm = self._get_llm()
        
        # 这里需要根据实际LLM接口调整
        # 示例实现
        try:
            # 如果LLM支持Function Calling
            if hasattr(llm, 'chat_with_tools'):
                return llm.chat_with_tools(messages, tools)
            
            # 否则使用普通调用，让LLM决定是否需要工具
            response = llm.invoke(
                self._build_prompt_with_tools(messages, tools)
            )
            
            # 解析响应，检查是否需要调用工具
            return self._parse_llm_response(response)
            
        except Exception as e:
            self.logger.error(f"LLM调用失败: {e}")
            return {"content": f"抱歉，处理失败: {str(e)}", "tool_calls": None}
    
    def _call_llm(self, messages: List[Dict]) -> Dict:
        """调用LLM（不带工具）。"""
        llm = self._get_llm()
        
        try:
            # 简单的消息拼接
            prompt = "\n".join([f"{m['role']}: {m['content']}" for m in messages])
            response = llm.invoke(prompt)
            return {"content": response, "tool_calls": None}
        except Exception as e:
            self.logger.error(f"LLM调用失败: {e}")
            return {"content": f"抱歉，处理失败: {str(e)}", "tool_calls": None}
    
    def _build_prompt_with_tools(self, messages: List[Dict], tools: List[Dict]) -> str:
        """构建带工具说明的提示词。"""
        # 工具说明
        tools_desc = "可用工具:\n"
        for tool in tools:
            func = tool.get("function", {})
            tools_desc += f"\n## {func.get('name')}\n"
            tools_desc += f"描述: {func.get('description')}\n"
            
            params = func.get('parameters', {}).get('properties', {})
            if params:
                tools_desc += "参数:\n"
                for name, info in params.items():
                    tools_desc += f"  - {name}: {info.get('description')}\n"
        
        tools_desc += """
        
如果需要使用工具，请用以下格式回复：
```tool_call
{
    "tool": "工具名称",
    "args": {"参数名": "参数值"}
}
```

如果不需要使用工具，直接回复答案。"""
        
        # 消息内容
        content = messages[-1].get("content", "")
        
        return f"{tools_desc}\n\n用户问题: {content}"
    
    def _parse_llm_response(self, response: str) -> Dict:
        """解析LLM响应，提取工具调用。"""
        import re
        
        # 检查是否有工具调用
        tool_call_match = re.search(r'```tool_call\s*(.*?)\s*```', response, re.DOTALL)
        
        if tool_call_match:
            try:
                tool_call_json = json.loads(tool_call_match.group(1))
                tool_name = tool_call_json.get("tool")
                tool_args = tool_call_json.get("args", {})
                
                # 生成唯一的tool_call_id
                import uuid
                tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
                
                return {
                    "content": None,
                    "tool_calls": [{
                        "id": tool_call_id,
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(tool_args, ensure_ascii=False)
                        }
                    }]
                }
            except json.JSONDecodeError:
                pass
        
        # 没有工具调用
        return {"content": response, "tool_calls": None}
    
    def _simple_generate(self, query: str, history: List[Dict] = None) -> Dict[str, Any]:
        """简单生成（无工具）。"""
        llm = self._get_llm()
        
        prompt = f"请回答以下问题：{query}"
        if history:
            context = "\n".join([f"{m['role']}: {m['content']}" for m in history[-4:]])
            prompt = f"对话历史:\n{context}\n\n{prompt}"
        
        try:
            response = llm.invoke(prompt)
            return {
                "answer": response,
                "tool_calls": [],
                "mode": "simple"
            }
        except Exception as e:
            return {
                "answer": f"抱歉，处理失败: {str(e)}",
                "tool_calls": [],
                "mode": "simple"
            }


# 便捷函数
def run_function_calling_agent(
    query: str,
    history: List[Dict] = None
) -> Dict[str, Any]:
    """运行Function Calling Agent。"""
    agent = FunctionCallingAgent()
    return agent.run(query, history)
