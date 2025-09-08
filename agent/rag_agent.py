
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
from langchain_milvus import Milvus, BM25BuiltInFunction
from documents.milvus_db import MilvusVectorSave
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.runnables import RunnableWithMessageHistory
from llm_models.all_llm import llm
from langchain_community.chat_message_histories import ChatMessageHistory
from tool.retrievere_tools import retriever_tool

prompt = ChatPromptTemplate.from_messages([
    ('system', '你是一个智能助手，尽可能的调用工具回答用户的问题'),
    MessagesPlaceholder(variable_name='chat_history', optional=True),  #这是一个提示词模板，让agent拥有记忆功能
    ('human','{input}'),
    MessagesPlaceholder(variable_name='agent_scratchpad', optional=True)  #用来存放agent执行过程中的一些中间状态
])

#准备rag的检索器


agent = create_tool_calling_agent(llm,[retriever_tool], prompt)

executor = AgentExecutor(agent=agent, tools=[retriever_tool])

# resp1 = executor.invoke({'input':'什么是EUV光刻机'})
#
# print(resp1)

store = {}

def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

agent_with_history = RunnableWithMessageHistory(
    executor,
    get_session_history,
    input_messages_key='input',
    history_massage_key='chat_history'
)

resp2 = agent_with_history.invoke(
    {'input': '什么是EUV光刻机？'},
    config={'configurable':{"session_id": 'zs123'}}  #指定相同的id，就会产生同样的聊天历史
)

resp3 = agent_with_history.invoke(
    {'input': 'EUV光刻机应用在哪些领域？'},
    config={'configurable': {"session_id": 'zs123'}}
)

print(resp2)

print("--" *10)

print(resp3)
#在最后resp3输出的格式中，output后面跟的是输出内容，其他的ai回答都是历史聊天记录