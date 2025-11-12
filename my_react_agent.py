from json import tool
import re
from typing import Optional, Tuple, List, final
from hello_agents import HelloAgentsLLM, ToolRegistry, Message, Config, ReActAgent
from sympy import Q
MY_REACT_PROMPT = """你是一个具备推理和行动能力的AI助手。你可以通过思考分析问题，然后调用合适的工具来获取信息，最终给出准确的答案。

## 可用工具
{tools}

## 工作流程
请严格按照以下格式进行回应，每次只能执行一个步骤：

**Thought:** 分析当前问题，思考需要什么信息或采取什么行动。
**Action:** 选择一个行动，格式必须是以下之一：
- `{{tool_name}}[{{tool_input}}]` - 调用指定工具
- `Finish[最终答案]` - 当你有足够信息给出最终答案时

## 重要提醒
1. 每次回应必须包含Thought和Action两部分
2. 工具调用的格式必须严格遵循：工具名[参数]
3. 只有当你确信有足够信息回答问题时，才使用Finish
4. 如果工具返回的信息不够，继续使用其他工具或相同工具的不同参数

## 当前任务
**Question:** {question}

## 执行历史
{history}

现在开始你的推理和行动：
"""

class MyReActAgent(ReActAgent):
    """
    重写ReActAgent以自定义行为
    """
    def __init__(
            self,
            name: str,
            llm: HelloAgentsLLM,
            tool_registry: ToolRegistry,
            system_prompt: Optional[str] = None, # 设定系统提示词，设定Agent的角色和行为
            max_steps: int = 5,
            config: Optional[Config] = None,
            custom_prompt: Optional[str] = None
        ):
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt,
            config=config,
            tool_registry=tool_registry
        )
        # 以上允许子类获取父类的所有属性和方法，以下同时添加自己特有的属性或功能，
        self.tool_registry = tool_registry
        self.max_steps = max_steps
        self.current_history: List[str] = []
        self.custom_prompt = custom_prompt or MY_REACT_PROMPT
        print(f"{name} ReAct Agent 初始化完成，最大步骤数: {max_steps}")

    def run(self, input_text: str, **kwargs) -> str:
        """重新run方法"""
        self.current_history = []
        current_steps = 0
        print(f"\n🤖 {self.name} 开始处理问题: {input_text}")

        while(current_steps < self.max_steps):
            current_steps += 1
            print(f"\n--- 第 {current_steps} 步 ---")

            # 构建提示词
            tools_desc = self.tool_registry.get_tools_description()
            prompt = self.custom_prompt.format(
                tools=tools_desc,
                history="\n".join(self.current_history),
                question=input_text
            )
            # 获取模型输出
            messages = [{"role": "user", "content": prompt}]
            response = self.llm.invoke(messages, **kwargs)
      
            # action是一个表达式
            thought, action = self._parse_output(response)

            if action and action.startswith("Finish"):
                final_answer = self._parse_action_input(action) # action中也包含最终答案
                # 保存到长期记录 一问一答
                # self._save_to_history(input_text, final_answer)
                return final_answer
            
            if action:
                tool_name, tool_input = self._parse_action(action)
                observation = self.tool_registry.execute_tool(tool_name, tool_input)
                self.current_history.append(f"\nAction: {action}\nObservation: {observation}")

        final_answer = "❌ 未能在规定步骤内得出答案。"
        # self._save_to_history(input_text, final_answer)
        return final_answer