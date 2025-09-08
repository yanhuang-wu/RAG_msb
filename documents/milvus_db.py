

# 在 milvus_db.py 开头添加以下代码
import sys
import os

# 获取当前脚本（milvus_db.py）的绝对路径
current_script_path = os.path.abspath(__file__)
# 获取当前脚本所在目录（documents/）
current_dir = os.path.dirname(current_script_path)
# 获取上一级目录（项目根目录，即 llm_models 所在的目录）
parent_dir = os.path.dirname(current_dir)
# 将上一级目录添加到 Python 的模块搜索路径
sys.path.append(parent_dir)

from langchain_core.documents import Document
from typing import List
from pymilvus import MilvusClient, DataType, Function, FunctionType,IndexType, AnnSearchRequest, RRFRanker
# from pymilvus import MilvusClient, IndexType
from pymilvus.client.types import MetricType
from llm_models.emmbeddings_model import bge_embedding
from langchain_milvus import Milvus, BM25BuiltInFunction

from documents.markdown_parser import MarkdownParser
from utils.env_util import MILVUS_URI, COLLECTION_NAME

class MilvusVectorSave:
    """
    把新的document数据插入到数据库中
    """

    def __init__(self):
        """自定义collection的索引定义"""
        self.vector_store_saved = None


    def create_collection(self):
        client = MilvusClient(uri=MILVUS_URI)

        schema = client.create_schema()
        schema.add_field(field_name='id', datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name='text', datatype=DataType.VARCHAR, max_length=6000, enable_analyzer=True,
                         analyzer_params={"tokenizer": "jieba", "filter": ["cnalphanumonly"]})  # 可以用中文分词器，也可以用jieba
        # analyzer_params={'type': 'chinese'})  #只有在某个字段需要进行全文检索的时候才需要分词
        schema.add_field(field_name='sparse', datatype=DataType.SPARSE_FLOAT_VECTOR)  # 稀疏向量不需要分词
        schema.add_field(field_name='category', datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name='dense', datatype=DataType.FLOAT_VECTOR, dim=512)  # 向量维度（必须与嵌入模型输出一致！这里对应BGE-small-zh-v1.5的512维）

        bm25_function = Function(
            name='text_bm25_emb',
            input_field_names=['text'],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25
        )

        schema.add_function(bm25_function)

        # 添加索引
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

        index_params.add_index(
            field_name="dense",
            index_name="dense_inverted_index",
            index_type=IndexType.HNSW,  # 稠密向量常用索引（平衡检索速度与精度）
            metric_type=MetricType.IP,   # 检索度量标准：内积（适合归一化后的向量，语义相似度越高内积越大）
            params={"M":16, "efConstruction": 64}  # HNSW参数：M=16（邻居数），efConstruction=64（构建时搜索范围）
        )

        if COLLECTION_NAME in client.list_collections():    #
            client.release_collection(collection_name=COLLECTION_NAME)   #释放集合
            client.drop_index(collection_name=COLLECTION_NAME, index_name='dense_inverted_index')   #删除稠密向量索引
            client.drop_index(collection_name=COLLECTION_NAME, index_name='sparse_inverted_index')  #删除稀疏向量索引
            client.drop_collection(collection_name=COLLECTION_NAME)       #删除就集合

        client.create_collection(
            collection_name=COLLECTION_NAME,
            schema=schema,
            index_params=index_params
        )

    def create_connection(self):
        """创建连接： milvus + langchain。pip install langchain-milvus"""

        self.vector_store_saved = Milvus(
            embedding_function=bge_embedding,  # 稠密向量嵌入函数（BGE模型，text→dense向量），这边调用的是huggingface的embeding模型
            collection_name=COLLECTION_NAME,
            builtin_function=BM25BuiltInFunction(),   # 关联BM25函数（text→sparse向量）
            vector_field=['dense', 'sparse'],   #指定 “哪些字段是向量字段，且需要参与检索计算
            consistency_level="Bounded",
            auto_id=True,
            connection_args={"uri": MILVUS_URI}
        )

    def add_documents(self, datas: List[Document]):
        """把新的document保存到milvus中"""
        self.vector_store_saved.add_documents(datas)


if __name__ == "__main__":
    file_path = "../test_load_pdf/md/performance_faq.md"
    parser = MarkdownParser()
    docs = parser.parse_markdown_to_documents(file_path)

    #写入数据进Milvus数据库
    mv = MilvusVectorSave()
    mv.create_connection()
    mv.add_documents(docs)

    client = mv.vector_store_saved.client
    #得到表结构
    desc_collection = client.describe_collection(
        collection_name=COLLECTION_NAME
    )
    print("表结构是：", desc_collection)

    #得到当前表的，所有的index
    res = client.list_indexes(
        collection_name=COLLECTION_NAME
    )
    print('表中的所有索引：', res)

    if res:
        for i in res:
            #得到索引的描述
            desc_index = client.describe_index(
                collection_name=COLLECTION_NAME,
                index_name=i
            )
            print(desc_index)

    result = client.query(
        collection_name = COLLECTION_NAME,
        filter="category == 'Title'", #查询category == Title的所有数据
        output_fields=['text', 'category', 'filename'],  #指定返回的字段 ,这边sparse不行，只能查询
    )

    print('测试 过滤查询的结果是：', result)