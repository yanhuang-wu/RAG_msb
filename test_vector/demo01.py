from langchain_community.embeddings import HuggingFaceBgeEmbeddings
# from llm_models.emmbeddings_model import bge_embedding
from langchain_huggingface import HuggingFaceEmbeddings

model_name = "BAAI/bge-small-zh-v1.5"
model_kwargs = {"device": "cuda"}
encode_kwargs={"normalize_embeddings": True}

bge_embedding = HuggingFaceEmbeddings(
    model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
)

embeddings = bge_embedding.embed_documents(
    [
        "hi,terer!",
        "oh,hello",
        "what's your name"
    ]
)

print(len(embeddings),len(embeddings[0]))