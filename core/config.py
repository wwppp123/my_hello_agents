from pydantic import BaseModel
from typing import Optional, Dict, Any
import os

class Config(BaseModel):
    """
    配置类
    """
    # LLM配置
    default_model: str = "gpt-3.5-turbo"
    default_provider: str = "openai"
    temperature: float = 0.7
    max_tokens: Optional[int] = None

    # 系统配置
    debug: bool = False # 是否开启调试模式
    log_level: str = "INFO" # 日志级别

    # 其他配置
    max_history_length: int = 100 # 最大历史记录长度

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量加载配置并创建Config实例
        
        该类方法提供了一种从系统环境变量读取配置值的便捷方式，
        用于初始化Config类的实例。当环境变量未设置时，会使用默认值。
        
        Returns:
            Config: 基于环境变量配置创建的Config实例
        
        环境变量映射关系:
            - DEBUG: 对应debug参数，支持'true'、'1'、'yes'等真值表示，默认为'false'
            - LOG_LEVEL: 对应log_level参数，默认为'INFO'
            - LLM_TEMPERATURE: 对应temperature参数，会被转换为浮点数，默认为0.7
            - MAX_TOKENS: 对应max_tokens参数，会被转换为整数，未设置时为None
        
        示例:
            >>> # 设置环境变量后使用
            >>> os.environ["DEBUG"] = "true"
            >>> config = Config.from_env()
            >>> print(config.debug)  # 输出: True
        """
        return cls(
            debug = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes"),
            log_level = os.getenv("LOG_LEVEL", "INFO"),
            temperature = float(os.getenv("LLM_TEMPERATURE", 0.7)),
            max_tokens = int(os.getenv("MAX_TOKENS")) if os.getenv("MAX_TOKENS") else None,
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return self.model_dump()