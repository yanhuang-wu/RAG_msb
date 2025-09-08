from langchain_community.document_loaders import PyPDFLoader



pdf_file = './1-s2.0-S2772516224000457-main.pdf'
loader = PyPDFLoader(file_path=pdf_file)

docs = loader.load()

print(f'doc的数量是:{len(docs)}')
#这边第一个docs对应的是pdf第一页，若还想把第一页进行语义切割，可以参考应用篇国产大模型chatGLMxxx的课时10学习RAG切割
print(docs[0].metadata)
print(docs[0].page_content)