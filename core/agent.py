# abstract base class : python标准库的一部分，定义接口规范，确保子类实现特定方法
from abc import ABC, abstractmethod
from typing import Optional, Any
from .message import Message
from .llm import HelloAgentsLLM
from .config import Config

class Agent(ABC):
    """Agent基类"""
    
    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None
    ):
        """初始化Agent实例
        
        Args:
            name (str): Agent的名称，用于标识不同的Agent实例
            llm (HelloAgentsLLM): 语言模型实例，Agent将使用该模型进行交互和生成响应
            system_prompt (Optional[str], optional): 系统提示词，用于指导Agent的行为和角色定位。默认为None
            config (Optional[Config], optional): 配置对象，包含Agent运行所需的各项配置参数。
                如果未提供，则创建一个默认的Config实例。默认为None
        
        Attributes:
            name (str): 存储Agent名称
            llm (HelloAgentsLLM): 存储语言模型实例
            system_prompt (Optional[str]): 存储系统提示词
            config (Config): 存储配置对象
            _history (list[Message]): 存储消息历史记录的私有列表，用于跟踪会话上下文
        """
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self._history: list[Message] = []

    # 强制子类必须实现run方法
    @abstractmethod
    def run(self, input_text: str, **kwargs) -> str:
        """运行Agent"""
        pass
    
    def add_message(self, message: Message):
        """添加消息到历史记录"""
        self._history.append(message)
    
    def clear_history(self):
        """清空历史记录"""
        self._history.clear()
    
    def get_history(self) -> list[Message]:
        """获取历史记录"""
        return self._history.copy()
    
    def __str__(self) -> str:
        return f"Agent(name={self.name}, provider={self.llm.provider})"