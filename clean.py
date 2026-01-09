import pdfplumber
import os
import re
from tqdm import tqdm
import json

def clean_text(text):
    """
    文本清洗函数:
    1. 去除不可见字符
    2. 合并被换行符截断的句子
    3. 去除中文之间的空格
    """
    if not text:
        return ""
    
    # 去除首尾空格
    text = text.strip()
    
    # 去除一些不可见字符
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    
    # 替换连续的空白符（包括换行）为一个空格
    text = re.sub(r'\s+', ' ', text)
    
    # 去除两个中文字符之间的空格
    # (?<=...) 是很多正则引擎支持的 lookbehind，Python re 模块支持固定长度的 lookbehind
    text = re.sub(r'(?<=[\u4e00-\u9fa5])\s+(?=[\u4e00-\u9fa5])', '', text)
    
    return text

def parse_pdf(file_path):
    """
    解析单个PDF文件
    """
    full_text = []
    
    try:
        with pdfplumber.open(file_path) as pdf:
            # 遍历每一页
            for i, page in enumerate(pdf.pages):
                # 提取文本
                text = page.extract_text()
                
                if text:
                    # 可以在这里加入逻辑：去除页眉页脚
                    # 例如：如果每一页的最上面一行都是相同的文档标题，可以通过坐标剔除
                    
                    cleaned = clean_text(text)
                    if len(cleaned) > 10: # 过滤掉字数太少的页面（可能是空白页或只有页码）
                        full_text.append({
                            "page_number": i + 1,
                            "content": cleaned
                        })
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        
    return full_text

def process_dataset(data_dir, output_file):
    """
    批量处理文件夹下的所有PDF
    """
    all_docs = []
    files = [f for f in os.listdir(data_dir) if f.endswith('.pdf')]
    
    print(f"检测到 {len(files)} 个PDF文件，开始解析...")
    
    for file in tqdm(files):
        file_path = os.path.join(data_dir, file)
        
        # 解析内容
        pages_content = parse_pdf(file_path)
        
        # 将文档平铺保存，或者按文档保存，建议保留文件名作为元数据
        for page in pages_content:
            all_docs.append({
                "source": file,
                "page": page['page_number'],
                "text": page['content']
            })
            
    # 保存结果为 JSONL 格式（每行一个 JSON，方便后续读取）
    with open(output_file, 'w', encoding='utf-8') as f:
        for doc in all_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + '\n')
            
    print(f"解析完成，结果已保存至 {output_file}")

# ================= 使用示例 =================
# 请将这里的路径替换为你实际的数据集路径
DATA_DIR = "C:\\Users\\20173\\Desktop\\大数据应用实践\\基于运营商文本数据的知识库检索\\数据集\\a榜数据集\\A_document"  # 你的PDF文件夹路径
OUTPUT_FILE = "parsed_data1.jsonl" # 输出结果文件

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        print(f"请创建文件夹 {DATA_DIR} 并放入PDF文件")
    else:
        process_dataset(DATA_DIR, OUTPUT_FILE)