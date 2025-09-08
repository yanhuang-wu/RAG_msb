from langchain_community.document_loaders import UnstructuredMarkdownLoader
from typing import List
# 在 milvus_db.py 开头添加以下代码
import sys
import os


current_script_path = os.path.abspath(__file__)
# 获取当前脚本所在目录（documents/）
current_dir = os.path.dirname(current_script_path)
# 获取上一级目录（项目根目录，即 llm_models 所在的目录）
parent_dir = os.path.dirname(current_dir)
# 将上一级目录添加到 Python 的模块搜索路径
sys.path.append(parent_dir)

from utils.log_utils import log
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from llm_models.emmbeddings_model import openai_embedding
class MarkdownParser:
    """
    专门负责md文件的解析和切片
    """
    def __init__(self):
        self.text_splitter = SemanticChunker(
            openai_embedding, breakpoint_threshold_type='percentile'   #使用百分位算法，计算句子间的向量差异，差异大于改百分位数的位置会被拆分
        )

    def text_chunker(self, datas: List[Document]) -> List[Document]:
        new_docs = []
        for d in datas:
            if len(d.page_content) > 5000:  # 内容超出阈值，则按照语义在切割
                new_docs.extend(self.text_splitter.split_documents([d]))#这个函数接受一个可迭代对象，所有要把它放到[]里面
            else:
                new_docs.append(d)
        return new_docs



    def parse_markdown_to_documents(self, md_file: str, encoding='utf-8') -> List[Document]:
        documents = self.parse_markdown(md_file)
        num = 0
        log.info(f'文件解析后的docs长度:{len(documents)}')
        for doc in documents:
            if doc.metadata['category'] == 'Title':
                num += 1
        print(f'原本文档中title个数为{num}')
        merged_documents = self.merge_title_content(documents)

        log.info(f'合并后的长度{len(merged_documents)}')

        chunk_documents = self.text_chunker(merged_documents)
        log.info(f'语义切割后的长度:{len(chunk_documents)}')

        return merged_documents


    def parse_markdown(self, md_file: str) -> List[Document]:
        loader = UnstructuredMarkdownLoader(
            file_path=md_file,
            mode='elements',  # 将md文件拆为结构化元素
            strategy = 'fast'
        )
        docs = []
        for doc in loader.lazy_load():
            docs.append(doc)

        return docs

    def merge_title_content(self, datas: List[Document]) -> List[Document]:
        """
        在这个函数中，parent_dict中装的是所有category为title的doc和没有parentid的内容。
        有的title是没有parent的，这种情况下他只会是title -> content的形式，前面不会再连一个一级大标题
        这种切法内容不会出现重复，除非说一级大标题下的第二个标题的parentid指向一级大标题，这种情况可能会重复
        """
        merged_data = []
        parent_dict = {} #保存所有父doc，key为当前夫doc的ID.更确切地说是所有类型为title的id
        for document in datas:
            metadata = document.metadata
            if 'languages' in metadata:
                metadata.pop('languages')  #因为languages的值是一个列表，这个数据类型milvus数据库不支持
            parent_id = metadata.get('parent_id', None)
            category = metadata.get('category', None)
            element_id = metadata.get('element_id', None)

            if category == 'NarrativeText' and parent_id is None: #是否为：内容document,且判断他是否是一个孤零零的没有父元素的document
                merged_data.append(document)
            if category == 'Title':
                document.metadata['title'] = document.page_content #增加一个新的字段
                if parent_id in parent_dict: #说明他不是顶级标题,若不是顶级标题，则把当前标题变成  顶级标题->次级标题  的形式
                    document.page_content = parent_dict[parent_id].page_content + "->" + document.page_content
                parent_dict[element_id] = document  #把类别为标题的doc放在字典中
            if category != 'Title' and parent_id: #把子内容归到其父标题里面去
                parent_dict[parent_id].page_content = parent_dict[parent_id].page_content + '->' + document.page_content
                parent_dict[parent_id].metadata['category'] = 'content'
        if parent_dict is not None:
            merged_data.extend(parent_dict.values())
        return merged_data

if __name__ == '__main__':
    file_path = "../test_load_pdf/md/performance_faq.md"
    parser = MarkdownParser()
    docs = parser.parse_markdown_to_documents(file_path)
    for item in docs:
        print(f"元数据：{item.metadata}")
        print(f"标题：{item.metadata.get('title',None)}")
        print(f"doc内容：{item.page_content}\n")
        print("------" * 10)

#这个例子中的分法，把每个一级标题