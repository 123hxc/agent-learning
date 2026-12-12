AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题

# 可用工具：
- `get_weather(city: str))`:查询指定城市的实时天气
- `get_attraction(city: str, weather: str)`:根据城市和天气搜索推荐的旅游景点

# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含一对Thougt和Action：

Thougt: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]

Action的格式必须是以下之一:
1. 调用工具:function_name(arg_name="arg_value")
2. 结束任务:Finish[最终答案]

# 重要提示:
- 每次只输出一对Thought-Action
- Action必须在同一行,不要换行
- 当收集到足够信息可以回答用户问题时,必须使用 Action: Finish[最终答案] 格式结束

请开始吧!
"""

import requests

def get_weather(city: str):
    """
    通过调用 wttr.in API 查询真实天气信息
    """

    url = f"https://wttr.in/{city}?format=j1"
    try:
        response = requests.get(url)
        # 检查状态响应码，如果出错了会抛出异常
        response.raise_for_status()
        data = response.json()

        current_condition = data['current_condition'][0]
        weather_desc = current_condition['weatherDesc'][0]['value']
        temp_c = current_condition['temp_C']

        return f"{city}当前天气:{weather_desc},气温{temp_c}摄氏度"
    except requests.exceptions.RequestException as e:
        return f"错误：查询天气时出错: {e}"
    except (KeyError, IndexError) as e:
        return f"错误：解析天气数据时出错，可能是城市名称无效: {e}"

import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

def get_attraction(city: str, weather: str) -> str:
    """
    根据城市和天气，使用Tavily Search API 搜索并返回优化后的景点推荐
    """
    # environ是os模块里的一个类字典对线，储存当前进程的操作系统环境变量集合
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "错误：未配置TAVILY_API_KEY"

    tavily = TavilyClient(api_key=api_key)
    # '{variable}'是一个占位符，表示在字符串中插入变量的值
    query = f"'{city}'在'{weather}'天气下最值得去的旅游景点推荐及理由"
    try:
        response = tavily.search(query=query,search_depth = "basic",include_answer=True)
        if response.get("answer"):
            return response["answer"]

        formatted_results = []
        for result in response.get("results",[]):
            formatted_results.append(f"- {result['title']}: {result['content']}")

        if not formatted_results:
            return "抱歉，没有找到相关旅游景点推荐"

        return "根据搜索，为您找到以下信息：\n"+"\n".join(formatted_results)
    except Exception as e:
        return f"错误：执行Tavily搜索时出现问题 - {e}"

available_tools = {
    "get_weather":get_weather,
    "get_attraction":get_attraction,
}

from openai import OpenAI

class OpenAICompatibleClient:
    """
    一个用于调用任何兼容OpenAI接口的LLM服务的客户端
    """
    def __init__(self,model: str,api_key:str,base_url:str):
        self.model = model
        self.client = OpenAI(api_key = api_key, base_url = base_url)

    def generate(self,prompt:str,system_prompt:str):
        print("正在调用大语言模型...")
        try:
            messages = [
                {'role':'system','content':system_prompt},
                {'role':'user','content':prompt}
            ] 
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                # 采用非流式输出，整段话一次性返回，而不是像流式输出那样一个字一个字返回
                stream=False,
            )
            answer = response.choices[0].message.content
            print("大语言模型相应成功")
            return answer
        except Exception as e:
            print(f"调用LLM API时发生错误：{e}")
            return "错误，调用LLM服务时出错"

import re

BASE_URL = "https://api.deepseek.com"
MODEL_ID = "deepseek-flash"
API_KEY = os.environ.get("DEEPSEEK_API_KEY")

llm = OpenAICompatibleClient(
    model = MODEL_ID,
    api_key = API_KEY,
    base_url = BASE_URL
)

user_prompt = "你好，请帮我查询一下今天南京鼓楼区的天气，然后根据天气推荐一个合适的旅游景点。"
prompt_history = [f"用户请求：{user_prompt}"]

print(f"用户输入:{user_prompt}\n"+"="*40)

for i in range(5):
    print(f"--- 循环 {i+1} --- \n")
    full_prompt = "\n".join(prompt_history)
    # system_prompt 和 user_promt 对应之前客户端设计的messages参数，前一个确定系统角色，后一个确定用户需求，两者结合打造出一个真实的场景
    llm_output = llm.generate(full_prompt,system_prompt=AGENT_SYSTEM_PROMPT)
    
    # \ 是转义符号，能把后面的字符转义成别的意思，比如\n表示换行,\\表示\,这一层转义在python层,处于上游
    # 使用 r' '表示不在python进行字符转义，这个r是raw的意思，把字符转义留到正则引擎进行处理，也就是下游
    # 如果不使用 r' ',直接用' ',那么需要再里面使用\\,如果不使用会出现什么结果呢
    # 就拿这个举例,如果用 '' 里面还不使用 \\,那么python会先对\这个字符进行处理,像\n python认识会转成换行符,\s python不认识就会原样保留,再这个字符串里面是没有问题的运气好,结果是生成一个一部分被改一部分没改的混合体
    # r'()'里的()是捕获组的意思,把字符串分组并进行捕获
    # .表示任意字符 *前面的东西出现0到多次 ?非贪婪,尽量少匹配而不是匹配到最后一个
    # (?=...)正向前瞻,零宽正向先行断言:意思是后面必须紧跟着...,但是这个...不算匹配结果
    # (?:...)非捕获组,打包...,但是不占group编号
    # \Z,字符串绝对结尾
    # re.DOTALL能让正则里的.匹配\n,不然遇到换行就会停
    # 所以整个字符串的意思就是,先匹配一个Thought-Action放入捕获组,然后对后面进行匹配.后面必须是两种结果,要么是绝对结尾,要么匹配一个Thought,Action,Observation开头的字符串,这个匹配不放入捕获组
    match = re.search(r'(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)',llm_output,re.DOTALL)
    if match:
        # truncated 是截断的意思
        # group(0)放的是整个字符串,group(1)放的是第一个捕获的字符串
        # strip()去掉收尾的空白字符
        # 判断后面是否有多余的输出,如果有就用截断的output
        truncated = match.group(1).strip()
        if truncated != llm_output.strip():
            llm_output = truncated
            print("已截断多余的 Thought-Action 对")
    print(f"模型输出:\n{llm_output}\n")
    prompt_history.append(llm_output)

    action_match = re.search(r"Action: (.*)",llm_output,re.DOTALL)
    if not action_match:
        observation = "错误: 未能解析到 Action 字段. 请确保你的回复严格遵循 'Thought: ... Action: ... ' 格式."
        observation_str = f"Observation: {observation}"
        print(f"{observation_str}\n"+"="*40)
        prompt_history.append(observation_str)
        continue
    action_str = action_match.group(1).strip()

    if action_str.startswith("Finish"):
        final_answer = re.match(r"Finish\[(.*)\]",action_str).group(1)
        print(f"任务完成，最终答案:{final_answer}")
        break
    # action_str 的形式：get_weather(city="南京") 
    # \w 等价于 [a-zA-Z0-9_] 下划线不会打断，这里用来读取tool_name
    tool_name = re.search(r"(\w+)\(",action_str).group(1)
    # 读取括号里面的参数
    args_str = re.search(r"\((.*)\)",action_str).group(1)
    # 把参数字典化，[^"]* 表示不是"的任意字符集合
    kwargs = dict(re.findall(r'(\w+)="([^"]*)"',args_str))
    # **：字典解包运算符，把字典中的每个键值对传入，这里等价于
    # kwargs = {'city': '北京', 'unit': 'celsius'}，available_tools[tool_name](**kwargs)相当于available_tools[tool_name](city='北京', unit='celsius')
    if tool_name in available_tools:
        observation = available_tools[tool_name](**kwargs)
    else:
        observation = f"错误：未定义的工具 '{tool_name}'"

    observation_str = f"Observation: {observation}"
    print(f"{observation_str}\n"+"="*40)
    prompt_history.append(observation_str)

    
