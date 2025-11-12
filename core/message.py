from typing import Literal, Optional, Dict, Any
from pydantic import BaseModel # 自动类型检查，自动补全 以及一些序列化功能
from datetime import datetime

# 声明某个变量只能取特定几个字面量
MessageRole = Literal["system", "user", "assistant", "tool"]

class Message(BaseModel): 
    """
    消息类
    """
    content: str
    role: MessageRole
    timestamp: datetime = None # 时间戳
    metadata: Optional[Dict[str, Any]] = None # 额外信息
    
    def __init__(self, content: str, role: MessageRole, **kwargs):
        # 这里是调用父类的初始化方法
        super().__init__(
            content=content,
            role=role,
            timestamp=kwargs.get("timestamp", datetime.now()),
            metadata=kwargs.get("metadata", {})
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """
        将消息转换为字典格式
        """
        return {
            "role": self.role,
            "content": self.content,
        }
    
    def __str__(self) -> str:
        return f"[{self.role}] {self.content}"