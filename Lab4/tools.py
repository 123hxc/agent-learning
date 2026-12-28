from dotenv import load_dotenv
load_dotenv()
import os
from serpapi import SerpApiClient
from typing import Dict,Any

def search(query:str)->str:
    """
    一个基于SerpApi的实战网页搜索引擎工具。
    能智能地解析搜索结果，优先返回直接答案或者知识图谱信息
    """
    print(f"Executing [SerpApi] Web Search:{query}")
    try:
        api_key = os.getenv("SERPAPI_API_KEY")
        if not api_key:
            return "Error:SERPAPI_API_KEY not configured in .env"
        params = {
            "engine":"google",
            "q":query,
            "api_key":api_key,
            "gl":"cn",
            "hl":"zh-cn",
        }
        client = SerpApiClient(params)
        results = client.get_dict()
        if "answer_box_list" in results:
            return "\n".join(results["answer_box_list"])
        if "answer_box" in results and "answer" in results["answer_box"]:
            return results["answer_box"]["answer"]
        if "knowledge_graph" in results and "description" in results["knowledge_graph"]:
            return results["knowledge_graph"]["description"]
        if "organic_results" in results and results["organic_results"]:
            snippets = [
                f"[{i+1}]{res.get('title'),''}\n{res.get('snippet'),''}"
                for i,res in enumerate(results["organic_results"][:3])
            ]
            return "\n\n".join(snippets)
        return f"sorry,haven't found the information about {query}"
    except Exception as e:
        return f"Error between search:{e}"

class ToolExecutor:
    def __init__(self):
        # 这里的数据结构用嵌套Dict,有几个好处,按名字取函数,查找为O(1),如果用tuple就是O(n)了;后面要扩展参数可以直接在内层嵌套的Dict里面加即可
        self.tools:Dict[str,Dict[str,Any]]={}
    # callable 是 Python 的内置函数，作用是判断一个对象是否可调用
    def registerTool(self,name:str,description:str,func:callable):
        if name in self.tools:
            print(f"Warning:tool '{name}' already exist,will be recovered")
        self.tools[name]={"description":description,"func":func}
        print(f"tool '{name}' registered")

    def getTool(self,name:str)->callable:
        return self.tools.get(name,{}).get("func")

    def getAvailableTools(self)->str:
        return "\n".join([
            f" - {name}:{info['description']}"
            for name,info in self.tools.items()
        ]
        )

if __name__ == '__main__':
    toolExecutor = ToolExecutor()    
    search_description = "一个网页搜索引擎。。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    toolExecutor.registerTool("Search",search_description,search)
    print("\n--- Available tools ---")
    print(toolExecutor.getAvailableTools())
    print("\n--- Execute Action:Search['英伟达最新的GPU型号是什么'] ---")
    tool_name = "Search"
    tool_input = "英伟达最新的GPU型号是什么"
    tool_function = toolExecutor.getTool(tool_name)
    if tool_function:
        observation = tool_function(tool_input)
        print(" --- Observation---\n"+observation)
    else:
        print(f"Error: could't find tool named '{tool_name}'")    