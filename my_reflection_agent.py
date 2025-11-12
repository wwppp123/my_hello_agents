DEFAULT_PROMPT = {
    "initial": """
    你是一个高级AI助手，具备强大的解决问题的能力。请根据以下要求完成任务：
    任务描述：{task}
    工具列表：{tools}
    请提供一个完整、准确的解决方案。

    
    """,
    "reflect": """
    你是一个AI审查专家。请认真审查以下内容：
    原始问题：{task}
    当前回答：{last_answer}
    如果你认为当前回答已经足够好，请回复“Finish”。否则，请给出具体的改进意见。
    """,
    "refine":"""
    你是一个AI改进专家。请根据以下要求改进回答：
    原始问题：{task}
    当前回答：{last_answer}
    改进意见：{reflect}
    请提供一个改进后的回答。
    """
}

from hello_agents import HelloAgentsLLM, ToolRegistry, Config, ReflectionAgent
from typing import Optional, Generator
class MyReflectionAgent(ReflectionAgent):
    """
    自定义反思型智能体
    """
    def __init__(
            self,
            name: str,
            llm: HelloAgentsLLM,
            tool_registry: ToolRegistry,
            system_prompt: Optional[str] = None,
            config: Optional[Config] = None,
            max_iterations: int = 5,
            custom_prompt: Optional[dict] = None
        ):
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt,
            config=config,
            custom_prompts=custom_prompt
        )
        self.tool_registry = tool_registry
        self.max_iterations = max_iterations
        self.custom_prompt = custom_prompt if custom_prompt else DEFAULT_PROMPT
        print(f"{name} 初始化完成")

    # 可以根据需要重写run方法或其他方法
    def run(self, input_text: str, **kwargs) -> str:
        print(f"\n🤖 {self.name} 开始处理任务: {input_text}")
        initial_prompt = self.custom_prompt["initial"].format(task=input_text)
        initial_res = self._get_llm_response(initial_prompt, **kwargs)
        print("\n--- 初始尝试结果 ---")
        print(initial_res)
        
        last_res = initial_res #默认初始答案
        last_reflect = "" #默认初始反思为空
        current_iteration = 0
        while(current_iteration < self.max_iterations):
            current_iteration += 1
            print(f"\n--- 第 {current_iteration} 轮迭代 ---")
            reflect_prompt = self.custom_prompt["reflect"].format(
                task = input_text,
                last_answer = last_res,
                reflect = "\n".join(last_reflect)
            )
            last_reflect = self._get_llm_response(reflect_prompt, **kwargs)
            print(f"\n反思结果:{last_reflect}")
            if "Finish" in last_reflect:
                print("\n无需改进")
                return last_res
            
            refine_prompt = self.custom_prompt["refine"].format(
                task = input_text,
                last_answer = last_res,
                reflect = last_reflect
            )
            print("\n--- 改进尝试结果 ---")
            last_res = self._get_llm_response(refine_prompt, **kwargs)
            print(f"\n改进结果:{last_res}")

        print("达到最大迭代次数，返回最后结果")
        return last_res

    def stream_run(self, input_text: str, **kwargs) -> Generator[str, None, str]:
        """
        流式运行反思型智能体（稳健实现）
        - 优先使用 llm.stream_invoke 进行流式调用
        - 若没有 stream_invoke，则回退到 llm.invoke（可能返回字符串或可迭代）
        - 每次从模型得到 chunk 时立即 yield，并同时拼接完整结果以用于后续反思/改进轮次
        """
        def _stream_from_prompt(prompt: str):
            """统一的流式调用适配器，返回一个生成器（yield chunk）"""
            messages = [{"role": "user", "content": prompt}]
            # 优先流式接口
            if hasattr(self.llm, "stream_invoke"):
                for chunk in self.llm.stream_invoke(messages, **kwargs):
                    yield chunk
                return
            # 回退：同步接口可能返回 str 或可迭代
            res = self.llm.invoke(messages, **kwargs)
            if isinstance(res, str):
                yield res
                return
            try:
                for chunk in res:
                    yield chunk
            except TypeError:
                # 最后兜底，强制转为字符串
                yield str(res)

        print(f"\n🤖 {self.name} 开始处理任务: {input_text}")

        # 初始答案：流式获取并拼接为完整字符串
        initial_prompt = self.custom_prompt["initial"].format(task=input_text)
        init_gen = _stream_from_prompt(initial_prompt) #转化为生成器回答
        init_full = ""
        print("\n--- 初始尝试结果 ---")
        for chunk in init_gen:
            init_full += chunk
            yield chunk
        last_res = init_full

        last_reflect = ""
        current_iteration = 0

        # 迭代改进：反思 -> 如需改进则生成改进答案
        while current_iteration < self.max_iterations:
            current_iteration += 1
            print(f"\n--- 第 {current_iteration} 轮迭代 ---")

            # 反思（stream）
            reflect_prompt = self.custom_prompt["reflect"].format(
                task=input_text,
                last_answer=last_res,
                reflect=last_reflect
            )
            reflect_gen = _stream_from_prompt(reflect_prompt)
            reflect_full = ""
            print("\n反思结果:", end="", flush=True)
            for chunk in reflect_gen:
                reflect_full += chunk
                yield chunk
            last_reflect = reflect_full

            # 如果反思指明完成（包含 Finish），结束并返回当前答案
            if "Finish" in last_reflect or "finish" in last_reflect.lower():
                print("\n无需进一步改进")
                yield last_res
                return

            # 改进答案（stream）
            refine_prompt = self.custom_prompt["refine"].format(
                task=input_text,
                last_answer=last_res,
                reflect=last_reflect
            )
            yield "\n--- 改进尝试结果 ---"
            refine_gen = _stream_from_prompt(refine_prompt)
            refine_full = ""
            print("\n改进结果:", end="", flush=True)
            for chunk in refine_gen:
                refine_full += chunk
                yield chunk
            last_res = refine_full

        # 达到最大迭代次数，返回最后结果
        print("\n达到最大迭代次数，返回最后结果")
        yield last_res
        

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    llm = HelloAgentsLLM()
    tool_registry = ToolRegistry()
    agent = MyReflectionAgent(
        name = "test_reflection_agent",
        llm = llm,
        tool_registry=tool_registry,
        max_iterations=3
    )
    question = "请给我写一份快速排序的c++代码"
    for chunk in agent.stream_run(question):
        # print("", end="", flush=True)
        pass
