from openai import OpenAI
from hello_agents import HelloAgentsLLM
from typing import Optional
import os
class MyLLM(HelloAgentsLLM):
    def __init__(self, 
                 model: Optional[str] = None,
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 provider: Optional[str] = "auto",
                 **kwargs
    ):
        if provider == "modelscope":
            print("Using ModelScope provider settings")
            self.provider = "modelscope"
            self.api_key = api_key or os.getenv("MODELSCOPE_API_KEY")
            self.base_url = base_url or "https://api-inference.modelscope.cn/v1/"

            if not self.api_key:
                raise ValueError("Missing ModelScope API key. Please set MODELSCOPE_API_KEY environment variable or provide api_key parameter.")
            
            self.model = model or os.getenv("MODELSCOPE_MODEL_ID") or "Qwen/Qwen2.5-VL-72B-Instruct"
            self.temperature = kwargs.get("temperature", 0.7)
            self.time_out = kwargs.get("time_out", 120)
            self.max_tokens = kwargs.get("max_tokens", 2048)

            # 与父类保持一致，使用 self.client 作为公开客户端引用
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.time_out,
            )
            # 为兼容可能使用 _client 的旧代码，保留别名
            self._client = self.client

        else:
            print("Using Father Class settings")
            # 用父类的初始化
            super().__init__(model=model, api_key=api_key, base_url=base_url, **kwargs)

