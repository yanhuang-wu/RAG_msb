from pymilvus import MilvusClient, DataType, Function, FunctionType


client = MilvusClient(url='http://49.232.181.98:19530')
schema = client.create_schema()

schema.add_field(field_name='id', datatype=DataType.INT64, is_primary=True, auto_id=True)
schema.add_field(field_name='text', datatype=DataType.VARCHAR, max_length=1000, enable_analyzer=True)
schema.add_field(field_name='sparse', datatype=DataType.SPARSE_FLOAT_VECTOR)  #这是一个向量类型


#进行稀疏嵌入的函数，从一个字段中读取原始数据，通过bm25算法，转化为向量，再把稀疏向量存到输出字段
bm25_function = Function(
    name="text_bm25_emb",
    input_field_names=["text"],
    output_field_names=["sparse"],
    function_type=FunctionType.BM25
)

schema.add_function(bm25_function)

#配置索引
index_params = client.prepare_index_params()
index_params.add_index(
field_name="sparse",
index_name="sparse_inverted_index",
index_type="SPARSE_INVERTED_INDEX", # 专属稀疏向量的索引类型
metric_type="BM25",
params={
    "inverted_index_algo":"DAAT_MAXSCORE",
    "bm25_k1": 1.6,  #控制词频的饱和度，范围为1.2-2.0之间,数值越大，专业术语在词频的排序越前面
    "bm25_b": 0.75,  #控制文档长度的标准化程度，值为0-1之间。为1的话就完全不归一化
},
)

#创建一张表
client.create_connection(
    collection_name='t_demo2',
    schema=schema,
    index_params=index_params
)

#插入数据
res = client.insert(
    't_demo2',
    [
    {'text': "information retrieval is a field of study"},
    {'text': "data mining and information retrieval overlap in research."},
    {"text": "Born in Maida Vale, London,Turing was raised in southern England."}
    ])

print(res)
#开始进行匹配搜索(全文搜索)

search_params = {'params':{'drop_ratio_search':0.2}} #搜索时忽略低重要度词汇的比例

resp = client.search(
    collection_name='t_demo2',
    data=['whats the focus of information retrieval?'],
    anns_field='sparse', #匹配的稀疏向量字段
    limit=3,  #返回三个结果
    search_params=search_params,
    output_fields=['text']  #默认返回只返回id和distance(相似度分数)，text是我们额外要求它返回的字段
)

print(resp)