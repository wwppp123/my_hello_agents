from dotenv import load_dotenv
from my_llm import MyLLM
import os
load_dotenv()
client = MyLLM()

response = client.think(
    messages=[{"role":"user","content":"介绍一下洛阳和西安的文化历史"}]
)

print(response)