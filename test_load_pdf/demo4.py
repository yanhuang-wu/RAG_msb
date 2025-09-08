from langchain_community.document_loaders import UnstructuredMarkdownLoader

loader = UnstructuredMarkdownLoader(
    file_path = "./md/operational_faq.md",
    mode='elements'  #将md文件拆为结构化元素
)

docs = loader.load()
print(f'doc数量为{len(docs)}')
print(docs[0].metadata)
print(docs[0].page_content)