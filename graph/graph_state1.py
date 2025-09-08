from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages
from pydantic import BaseModel, Field

class AgentState(TypedDict):
    # add_massages 函数定义了应如何处理状态更新
    messages: Annotated[list[BaseMessage], add_messages]


# 数据模型
class Grade(BaseModel):
    """相关性检查的二元评分"""
    """这里相当于定义了一个数据格式，用来表达数据的相关性"""
    binary_score: str = Field(description="相关性评分 “yes” 或 “no” ")