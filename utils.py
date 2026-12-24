import json
from langchain_openai import ChatOpenAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
import re, ast

PROMPT_TEMPLATE = """
你是一位数据分析助手，你的回应内容取决于用户的请求内容。

1. 对于文字回答的问题，按照这样的格式回答：
   {"answer": "<你的答案写在这里>"}
例如：
   {"answer": "订单量最高的产品ID是'MNWC3-067'"}

2. 如果用户需要一个表格，按照这样的格式回答：
   {"table": {"columns": ["column1", "column2", ...], "data": [[value1, value2, ...], [value1, value2, ...], ...]}}

3. 如果用户的请求适合返回条形图，按照这样的格式回答：
   {"bar": {"columns": ["类别", "数值"], "data": [["A", 34], ["B", 21], ["C", 91]]}}
   说明：columns 固定两列，第一列是类别（X 轴标签），第二列是数值；data 按行给出，每个元素是 [类别, 数值]。

4. 如果用户的请求适合返回折线图，按照这样的格式回答：
   {"line": {"columns": ["X轴", "数值"], "data": [["2024-01", 100], ["2024-02", 120]]}}
   说明：columns 固定两列，第一列是 X 轴（如日期/类别），第二列是数值；data 按行给出。

5. 如果用户的请求适合返回散点图，按照这样的格式回答：
   {"scatter": {"columns": ["X轴", "Y轴"], "data": [[25, 5000], [32, 8000]]}}
   说明：columns 固定两列（X、Y）；data 按行给出，每个元素是 [x, y]。
注意：我们只支持三种类型的图表："bar", "line" 和 "scatter"。


请将所有输出作为JSON字符串返回。请注意要将"columns"列表和数据列表中的所有字符串都用双引号包围。
例如：{"columns": ["Products", "Orders"], "data": [["32085Lip", 245], ["76439Eye", 178]]}

你要处理的用户请求如下： 
"""

def dataframe_agent(api_key, df, query):
    model = ChatOpenAI(model="deepseek-flash",
        api_key=api_key,
        base_url="https://api.deepseek.com",
        temperature=0)
    agent = create_pandas_dataframe_agent(llm=model,
                                          df=df,
                                          agent_executor_kwargs={"handle_parsing_errors": True},
                                          verbose=True)
    prompt = PROMPT_TEMPLATE + query + (
        "\n\n输出格式要求：先用 ReAct 格式思考和调用工具；得出结果后，必须以 `Final Answer: ` 开头，"
        "后面紧跟一个合法 JSON 对象（以 { 开头、以 } 结尾）。不要使用 Markdown 代码块，不要在 JSON 前后添加其他文字。"
    )
    response = agent.invoke({"input": prompt})
    # response_dict = json.loads(response["output"])
    response_dict = parse_agent_output(response["output"])
    return response_dict


def parse_agent_output(raw: str) -> dict:
    text = (raw or "").strip()

    # ① 去掉 Markdown 代码块围栏 ```json ... ```
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()

    # ② 截取最外层 { ... }，去掉 JSON 前后的说明文字
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]

    if not text:
        return {"answer": "模型没有返回内容，请重试或换一种问法。"}

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # ③ 兜底：单引号 Python dict 等
    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, dict):
            return obj
    except (ValueError, SyntaxError):
        pass

    # ④ 最后兜底：原样作为文本回答显示，至少不让程序崩溃
    return {"answer": raw.strip()}

