import os
import nltk

# 手动设置 NLTK 数据目录（替换为你的实际路径）
nltk_data_path = "/home/ubuntu/nltk_data"
os.environ["NLTK_DATA"] = nltk_data_path
nltk.data.path = [nltk_data_path]  # 强制只使用该路径
nltk.download('punkt_tab')  # 专门下载缺失的 punkt_tab 资源

# 测试是否能加载数据包
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag

try:
    tokens = word_tokenize("Test NLTK installation.")
    tagged = pos_tag(tokens)
    print("NLTK 正常工作：", tagged)
except Exception as e:
    print("NLTK 仍有错误：", e)