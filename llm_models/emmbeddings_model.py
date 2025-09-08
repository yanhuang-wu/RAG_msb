from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from utils.env_util import OPENAI_API_KEY
from langchain_huggingface import HuggingFaceEmbeddings

openai_embedding = OpenAIEmbeddings(
    openai_api_key=OPENAI_API_KEY,
    openai_api_base='https://xiaoai.plus/v1'
)



# sentence_transformers
model_name = "BAAI/bge-small-zh-v1.5"
model_kwargs = {"device": "cuda"}
encode_kwargs={"normalize_embeddings": True}
bge_embedding = HuggingFaceEmbeddings(
    model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
)