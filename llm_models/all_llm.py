from langchain_openai import ChatOpenAI

from utils.env_util import DEEPSEEK_API_KEY,OPENAI_API_KEY


llm = ChatOpenAI(
    temperature=0,
    model='gpt-4o-mini',
    api_key =OPENAI_API_KEY,
    base_url="https://xiaoai.plus/v1"
)



