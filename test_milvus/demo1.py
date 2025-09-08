from pymilvus import MilvusClient
import numpy as np


#初始化Milvus客户端
#参数 ./milvus_demo制定了本地数据库文件的路径
client = MilvusClient(url='http://49.232.181.98:19530')

client.drop_collection(collection_name="demo_collection")
# 创建集合（collection）
# 集合类似于关系型数据库中的表，用于存储向量和其他字段
client.create_connection(
    collection_name="demo_collection", #集合名称指定
    dimension= 384  #向量维度都为384
)

docs = [
    "Artificial intelligence was founded as an academic discipline in 1956.", #文档1
    "Alan Turingwas the firstperson to conduct substantial research in AI.",#文档2
    "Born in Maida Vale, London,Turing was raised in southern England.", #文档3
]

vectors = [[np.random.uniform(-1, 1) for _ in range(384)] for _ in range(len(docs))]

data = [
    {"id": i, "vector":vectors[i], "text": docs[i], 'subject': "history"}
    for i in range(len(vectors))
]

res = client.insert(
    collection_name='demo_collection',
    data=data,
)

print("Insert result:",res)

#把数据库的collection索引删除
client.release_collection(collection_name='demo_collection')
#把数据库里面的某一个collection刷新一下，放到内存中。属于优化作用的代码
client.load_collection(collection_name='demo_collection')

res = client.search(
    collection_name="demo_collection",
    data=[vectors[0]], #查询向量,执行相似性搜索.这边默认如果传了data，就是用ann相似性搜索
    filter="subject == 'history'",  #只返回主题为history的记录
    limit=2,
    output_fields=['text','subject']
)

print("Query result:", res)

#根据条件删除记录
# res = client.delete(
#     collection_name='demo_collection',
#     filter="subject == 'history'",
# )