from documents.milvus_db import MilvusVectorSave
from langchain_core.tools import create_retriever_tool


"使用langchain的检索其进行混合检索, 老师说用这种方法最好"
mv = MilvusVectorSave()
mv.create_connection()
# res = mv.vector_store_saved.similarity_search_with_score(
#     query='现在，最先进的纳米级清洗技术是什么？',
#     k=3,
#     ranker_type='rrf', #第二个值"weighted"
#     ranker_params={"k":100 }  #rrf算法的平滑因子，为100时更注重平衡性和多样性，为60时更重视精确度
# )  #执行混合检索

retriever = mv.vector_store_saved.as_retriever(     #返回一个retriever对象,也叫检索器
    search_type='similarity',  #仅返回相似度超过阈值的文档
    search_kwargs={
        "k": 3,
        "score_threshold": 0.1,
        "ranker_type":"rrf",
        "ranker_params": {"k":100},
        'filter': {"category": "content"}
    }
)

#把检索器变成智能体的工具
retriever_tool = create_retriever_tool(
    retriever,   #检索器本体
    'rag_retriever',  #名字
    '搜索并返回关于’半导体和芯片‘的信息，内容覆盖：半导体和芯片的封装测试，光刻胶等' #检索其的描述
)