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
from utils.env_util import MILVUS_URI, COLLECTION_NAME
from documents.markdown_parser import MarkdownParser
from pymilvus import MilvusClient, DataType, Function, FunctionType, AnnSearchRequest, RRFRanker
from llm_models.emmbeddings_model import bge_embedding
def test1():
    # 第一种
    mv = MilvusVectorSave()
    mv.create_connection(is_first=False)  # 创建连接

    # result = mv.vector_store_saved.similarity_search(
    result = mv.vector_store_saved.similarity_search_with_score(  # 比起上面那个还会返回第二个值，即检索的分数
        query='现在，最先进的纳米级清洗技术是什么？',
        k=5,  # 返回两条数据
        expr='category == "Title"',  # 查询所有category == content的数据  ,在这里面过滤条件的key要写expr，不能写filter，不然没法过滤
    )

    for doc in result:
        print(doc)

def test2():
    client = MilvusClient(uri=MILVUS_URI)

    schema = client.create_schema()
    schema.add_field(field_name='id', datatype=DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field(field_name='text', datatype=DataType.VARCHAR, max_length= 6000,enable_analyzer=True,
                     analyzer_params={"tokenizer": "jieba", "filter": ["cnalphanumonly"]})  #可以用中文分词器，也可以用jieba
                     # analyzer_params={'type': 'chinese'})  #只有在某个字段需要进行全文检索的时候才需要分词
    schema.add_field(field_name='sparse', datatype=DataType.SPARSE_FLOAT_VECTOR)     #稀疏向量不需要分词
    schema.add_field(field_name='category', datatype=DataType.VARCHAR, max_length=1000)

    bm25_function = Function(
        name='text_bm25_emb',
        input_field_names=['text'],
        output_field_names=["sparse"],
        function_type=FunctionType.BM25
    )

    schema.add_function(bm25_function)

    #添加索引
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="sparse",
        index_name="sparse_inverted_index",
        index_type="SPARSE_INVERTED_INDEX",  # 专属稀疏向量的索引类型
        metric_type="BM25",
        params={
            "inverted_index_algo": "DAAT_MAXSCORE",
            "bm25_k1": 1.2,  # 控制词频的饱和度，范围为1.2-2.0之间,数值越大，专业术语在词频的排序越前面
            "bm25_b": 0.75,  # 控制文档长度的标准化程度，值为0-1之间。为1的话就完全不归一化
        },
    )

    if 'demo' in client.list_collections():
        client.release_collection(collection_name='demo')
        client.drop_index(collection_name='demo', index_name='dense_inverted_index')
        client.drop_index(collection_name='demo', index_name='sparse_inverted_index')
        client.drop_collection(collection_name='demo')

    client.create_collection(
        collection_name='demo',
        schema=schema,
        index_params=index_params
    )

def test3():
    """往collection中插入数据"""
    vector_store = Milvus(
        embedding_function=None,
        collection_name='demo',
        builtin_function=BM25BuiltInFunction(output_field_names='sparse'),
        vector_field=['sparse'],
        consistency_level="Bounded",
        auto_id=True,
        connection_args={"uri": MILVUS_URI}
    )

    file_path = '/tmp/pycharm_project_198/md/tech_report_057voc3p.md'
    parser = MarkdownParser()
    docs = parser.parse_markdown_to_documents(file_path)

    vector_store.add_documents(docs)

def test4():
    vector_store = Milvus(
        embedding_function=None,
        collection_name='demo',
        builtin_function=BM25BuiltInFunction(output_field_names='sparse'),
        vector_field=['sparse'],
        consistency_level="Bounded",
        auto_id=True,
        connection_args={"uri": MILVUS_URI}
    )

    #这边用ANN近邻搜索来代替全文搜索，因为全文搜索没有单独的api，而且我们表中没有密集向量，所以这肯定是全文检索
    res = vector_store.similarity_search_with_score(
        query='等离子体是我家的猫',
        k=2,
    )

    for doc in res:
        print(doc)

def test5():
    """采用pymilvus的库来进行检索"""
    client = MilvusClient(uri=MILVUS_URI)
    res = client.search(
        collection_name='demo',
        data=['半导体表面特征改善'],
        anns_field='sparse', #搜索的字段
        output_fields=['text', 'id', 'category'], #返回的字段
        limit=3,
        search_params={"params": {'drop_ratio_search': 0.2}} #搜索时要忽略的低重要性词语的比例
    )
    for item in res[0]:
        print(item)

def test7():
    """使用pymilvus的混合检索"""
    client = MilvusClient(uri=MILVUS_URI)


    search_params_1 = {
        'data': [bge_embedding.embed_query('现在，最先进的纳米级清洗技术是什么？')],
        'anns_field': 'dense',
        "param":{
            "metric_type": "IP",  #类
            "params": {"nprobe": 10}  #提高
        },
        "limit": 5
    }
    req1 = AnnSearchRequest(**search_params_1)  # 密集向量搜索请求对象

    search_params_2 = {
        'data': ['纳米级清洗技术是什么？'],
        'anns_field': 'sparse',
        "param": {
            "metric_type": "BM25"
        },
        "limit": 5
    }
    req2 = AnnSearchRequest(**search_params_2)  # 稀疏向量搜索请求对象


    res = client.hybrid_search(
        collection_name=COLLECTION_NAME,
        reqs=[req1, req2],
        ranker = RRFRanker(60), #增强多路检索的一个公平性
        limit=5,
        output_fields=['text', 'title', 'category']
    )

    for hit in res:
        print('topN的结果：')
        for item in hit:
            print(item)

def test8():
    "使用langchain对milvus进行混合检索"
    mv = MilvusVectorSave()
    mv.create_connection()
    res = mv.vector_store_saved.similarity_search_with_score(
        query='现在，最先进的纳米级清洗技术是什么？',
        k=3,
        ranker_type='rrf', #第二个值"weighted"
        ranker_params={"k":100 }  #rrf算法的平滑因子，为100时更注重平衡性和多样性，为60时更重视精确度
    )  #执行混合检索


    for item in res:
        print(item)

def test9():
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

    res = retriever.invoke('介绍一下：光刻机分为哪几种？')


    for item in res:
         print(item)


if __name__ == '__main__':
    # test2()  #创建表结构
    # test3()  #插入数据
    # test5()  #查询数据
    # test7()
    # test8()
    # test4()  #测试全文检索，不
    test9()