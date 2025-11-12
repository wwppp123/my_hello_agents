from hello_agents import HelloAgentsLLM
from my_react_agent import MyReActAgent
from hello_agents import ToolRegistry, Message, Config
from dotenv import load_dotenv

load_dotenv()  # 从 .env 文件加载环境变量

def test():
    llm = HelloAgentsLLM()
    tool_registry = ToolRegistry()
    print(llm.model)
    # 注册一个工具以便进行测试
    try:
        from hello_agents import calculate
        tool_registry.register_function("calculate", "计算表达式", calculate)
        print("calculate 工具注册成功") 
    except ImportError:
        print("calculate 工具未找到，跳过注册")

    # 注册搜索工具（如果可用）
    try:
        from hello_agents import search
        tool_registry.register_function("search", "搜索互联网信息", search)
        print("✅ 搜索工具注册成功")
    except ImportError:
        print("⚠️ 搜索工具未找到，跳过注册")

    agent = MyReActAgent(
        name="测试ReActAgent",
        llm=llm,
        tool_registry=tool_registry,
        max_steps=3
    )

    print("测试1：计算数学表达式")
    ques1 = "计算 12 乘以 8 加上 15 的结果是多少？" \
    
    try:
        res=agent.run(ques1)
        print(res)
    except Exception as e:
        print(f"测试1失败：{e}")

    print("\n测试2：搜索信息")
    ques2 = "谁是2024年奥运会的主办城市？"
    try:
        res=agent.run(ques2)
        print(res)
    except Exception as e:
        print(f"测试2失败：{e}")

    print("\n测试3：多步推理")
    complex_question = "如果一个班级有30个学生，其中60%是女生，那么男生有多少人？请先计算女生人数，再计算男生人数。"
    
    try:
        result3 = agent.run(complex_question)
        print(f"\n🎯 测试3结果: {result3}")
    except Exception as e:
        print(f"❌ 测试3失败: {e}")

    
     # 查看对话历史
    print(f"\n📝 对话历史记录: {len(agent.get_history())} 条消息")

     # 显示工具使用统计
    print(f"\n🛠️ 可用工具数量: {len(tool_registry._tools)}")
    print("已注册的工具:")
    for tool_name in tool_registry._tools.keys():
        print(f"  - {tool_name}")
    
    print("\n🎉 测试完成！")

if __name__ =="__main__":
    test()
