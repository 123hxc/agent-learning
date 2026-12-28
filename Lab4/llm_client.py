import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import List,Dict

load_dotenv()

class HelloAgentsLLM:
    def __init__(self,model:str=None,apiKey:str=None,baseUrl:str=None,timeout:int=0):
        self.model = model or os.getenv("LLM_MODEL_ID")
        apiKey = apiKey or os.getenv("LLM_API_KEY")
        baseUrl = baseUrl or os.getenv("LLM_BASE_URL")
        timeout = timeout or int(os.getenv("LLM_TIMEOUT",60))
        # all() 判断这里面的所有元素是否为True,这里就要求这三个值必须非空
        if not all([self.model,apiKey,baseUrl]):
            raise ValueError("model id,apiKey and baseUrl must be defined in .env")
        self.client = OpenAI(api_key=apiKey,base_url=baseUrl,timeout=timeout)

    def think(self,messages:List[Dict[str,str]],temperature:float = 0)-> str:
        try:
            response = self.client.chat.completions.create(
                model= self.model,
                messages = messages,
                temperature=temperature,
                stream= True,
            )
            print("LLM run response successfully")
            collected_content = []
            # chunk是流式响应里的一个数据块,delta是本次新增内容
            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content or ""
                print(content,end="",flush=True)
                # 模型无状态，记忆是调用方的责任
                collected_content.append(content)
            print()
            return "".join(collected_content)    
        except Exception as e:
            print(f"error between use LLM:{e}")
            return None

if __name__ == '__main__':
    try:
        llmClient = HelloAgentsLLM()
        exampleMessages = [
            {"role":"system","content":"You are a helpful assistant that writes Python code."},
            {"role":"user","content":"写一个快速排序算法"}        
        ]
        print("--- Calling LLM ---")
        responseText = llmClient.think(exampleMessages)
        if responseText:
            print("\n LLM response successfully")
            print(responseText)
    except ValueError as e:
        print(e)        