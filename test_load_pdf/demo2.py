from langchain_unstructured import UnstructuredLoader
import json
pdf_file = '/tmp/pycharm_project_198/test_load_pdf/layout-parser-paper.pdf'

def write_json(data,file_name):
    with open('./output' +file_name, 'w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

loader = UnstructuredLoader(
    file_path=pdf_file,
    strategy='hi_res',
    partition_via_api=False,
)

docs = []
counter = 0
for doc in loader.lazy_load():
    docs.append(doc)
    json_file_name = str(doc.metadata.get('page_number')) + '_' + str(counter) + '.json'
    counter += 1
    write_json(doc.model_dump(), json_file_name) #把doc的内容转换为字典

print("doc的数量是", len(docs))
print(docs[0].metadata)
print(docs[0].page_content)
print('hello,world')
