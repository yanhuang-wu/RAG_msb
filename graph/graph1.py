import sys
import os
import time
# 获取当前脚本（milvus_db.py）的绝对路径
current_script_path = os.path.abspath(__file__)
# 获取当前脚本所在目录（documents/）
current_dir = os.path.dirname(current_script_path)
# 获取上一级目录（项目根目录，即 llm_models 所在的目录）
parent_dir = os.path.dirname(current_dir)
# 将上一级目录添加到 Python 的模块搜索路径
sys.path.append(parent_dir)
from langgraph.graph import StateGraph
from typing import Literal, List
import uuid
from langgraph.checkpoint.memory import MemorySaver
from graph.agent_node import agent_node
from graph.graph_state1 import AgentState
from tool.retrievere_tools import retriever_tool
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.constants import START, END
from graph_state1 import Grade
from llm_models.all_llm import llm
from graph.rewrite_node import rewrite
from utils.log_utils import log
from langchain_core.prompts import PromptTemplate
from graph.generate_node import generate
from draw_png import draw_graph
from utils.print_utils import _print_event

def grade_documents(state) -> Literal["generate", "rewrite"]:
    """
    判断检索到的文档是否和问题相关
    :param state（message） 当前状态
    :return: str：判断结果，文档是否相关
    """
    log.info("---检查document相关性-----")
    #带有结构化输出的LLM
    llm_with_structured = llm.with_structured_output(Grade) #deepseek不支持结构化输出，指的是我们提供一个json模板，模型按照这样输出,这边是我们定义的grade


    prompt = PromptTemplate(
        template="""你是一个评估检索文档与用户问题相关性的评分专家。\n
            这是检索到的文档：\n\n {context} \n\n
            这是用户的问题： {question} \n
            如果文档包含与用户问题相关的关键词或语义含义，则评为相关。 \n
            给出二元评分 'yes' 或 'no' 来表示文档是否与问题相关.""",
        input_variables=["context", "question"]
    )

    #处理链
    chain = prompt | llm_with_structured

    messages = state["messages"]
    last_message = messages[-1]

    question = messages[0].content  #
    docs = last_message.content

    scored_result = chain.invoke({"question": question, "context": docs})   #执行链，，给他字典的输入和输出

    score = scored_result.binary_score   #因为我们在Grade中定义了模型返回

    if score == "yes":
        print("---输出：文档相关---")
        return "generate"

    else:
        print("---输出：文档不相关---")
        print(score)
        return "rewrite"


#定义一个新的工作流图
workflow = StateGraph(AgentState)

#添加节点，编号的节点py代码放进来并取名字，稍后可以看看他们之间是否有统一的格式
workflow.add_node('agent', agent_node)
workflow.add_node('retrieve', ToolNode([retriever_tool]))
workflow.add_node('rewrite', rewrite)
workflow.add_node('generate', generate)

workflow.add_edge(START, 'agent')   #这里的START是一个固定字段，表示工作流的开始，连的边是单向边
workflow.add_conditional_edges(
    'agent',
    tools_condition,
    {
        'tools':'retrieve',
        END: END
    }
)

workflow.add_conditional_edges(
    'retrieve',
    grade_documents,
)
#

workflow.add_edge(    #编写固定边，即实线边
start_key='rewrite',
end_key='agent'
)

workflow.add_edge(start_key='generate', end_key=END)

graph = workflow.compile()

memory = MemorySaver()

#编译状态图，配置检查点为memory，配置中断点
graph = workflow.compile(checkpointer=memory)

# draw_graph(graph, 'graph_rag1-2.png')   #可以把图结构画出来

config = {
    "configurable":{
        #检查点由session_id访问
        "thread_id": str(uuid.uuid4())    #让 checkpointer=memory 能根据这个 ID 存储 / 读取对应的会话状态（避免不同对话的状态混淆）。支持多用户 / 多会话并行处理，每个会话有独立的状态存储。
    }
}

_printed = set()  #set集合，避免重复打印

#执行工作流
while True:
    question = input('用户： ')
    if question.lower() in ['q', 'exit', 'quit']:
        log.info('对话结束，拜拜！')
        break
    else:
        inputs = {
            "messages": [
                ("user", question)
            ]
        }
        events = graph.stream(inputs,config=config, stream_mode="values")
        # 打印消息
        for event in events:
            _print_event(event, _printed)
