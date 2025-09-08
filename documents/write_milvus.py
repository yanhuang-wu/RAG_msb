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
from utils.log_utils import log
from documents.markdown_parser import MarkdownParser
from documents.milvus_db import MilvusVectorSave
from multiprocessing import Queue
import multiprocessing

# 采用分布式，多进程的方式把还海量数据写入Milvus数据库

def file_parser_process(dir_path :str, output_queue: Queue, batch_size: int = 20):
    log.info(f"解析进程开始扫描目录: {dir_path}")

    md_files = [
        os.path.join(dir_path, f)
        for f in os.listdir(dir_path)
        if f.endswith('.md')
    ]

    if not md_files:
        log.warning("警告: 未找到任何md文件")
        output_queue.put(None)
        return

    parser = MarkdownParser()
    doc_batch = []
    for file_path in md_files:
        try:
            docs = parser.parse_markdown_to_documents(file_path)
            if docs:
                doc_batch.extend(docs)

            #达到批次大小发送到队列中
            if len(doc_batch) >= batch_size:
                output_queue.put(doc_batch.copy()) #发送他的拷贝值
                doc_batch.clear()  #清空当前缓冲区的所有批次数据

        except Exception as e:
            log.error(f"解析失败 {file_path}: {str(e)}")
            log.exception(e)

    #发送剩余文档
    if doc_batch:
        output_queue.put(doc_batch.copy())  #这边判断一下是不是要copy

    #发送终止信号
    output_queue.put(None)
    log.info(f'解析完成， 共处理{len(md_files)}个文件')

def milvus_writer_process(input_queue: Queue):
    log.info("Mlivus写入进程启动")

    mv = MilvusVectorSave()
    mv.create_connection()
    total_count = 0
    while True:
        try:
            datas = input_queue.get() #阻塞的函数
            if datas is None:  # 收到了终止的信号
                break

            if isinstance(datas, list):
                mv.add_documents(datas)
                total_count += len(datas)
                log.info(f"累计已写入： {total_count}个文档")
        except Exception as e:
            log.error("写入数据失败")
            log.exception(e)


        log.info(f"写入进程结束，总计写入{total_count}个文档")

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    md_dir = "/tmp/pycharm_project_198/md"  #那些tech的东西
    queue_maxsize = 20 #队列最大容量（防止内存溢出）

    mv = MilvusVectorSave()
    mv.create_collection()

    #创建进程间通信队列
    docs_queue = Queue(maxsize=queue_maxsize)

    #启动子进程
    parser_proc = multiprocessing.Process(
        target=file_parser_process,
        args=(md_dir, docs_queue)
    )
    writer_proc = multiprocessing.Process(
        target=milvus_writer_process,
        args=(docs_queue,)
    )

    parser_proc.start()
    writer_proc.start()

    #等待进程结束
    parser_proc.join()
    writer_proc.join()

    print("系统提示：所有任务完成")