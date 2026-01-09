import json
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import os
import time
import hashlib

# ================= 配置参数 =================
INPUT_FILE = "parsed_data.jsonl"    # 第一步生成的文件
DB_PATH = "./chroma_db"             # 向量数据库存储路径
COLLECTION_NAME = "operator_kb"     # 集合名称

# 模型名称/路径：支持通过环境变量 ST_MODEL_NAME 覆盖（例如本地路径 C:\models\bge-large-zh-v1.5）
MODEL_NAME = os.getenv("ST_MODEL_NAME", "BAAI/bge-large-zh-v1.5")

# HuggingFace/SBERT 缓存目录：避免下载到用户目录导致权限/路径问题；也便于断点续传
# 优先使用 C:\hf_cache（如果存在且有模型），否则用项目本地目录
if os.path.exists("C:\\hf_cache\\sbert\\models--BAAI--bge-large-zh-v1.5"):
    _DEFAULT_HF_HOME = "C:\\hf_cache"
else:
    _DEFAULT_HF_HOME = os.path.abspath("./hf_cache")
HF_HOME = os.getenv("HF_HOME", _DEFAULT_HF_HOME)
os.environ.setdefault("HF_HOME", HF_HOME)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(HF_HOME, "hub"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", os.path.join(HF_HOME, "sbert"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# 离线模式：避免加载模型时尝试联网check更新而导致 SSL 错误
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# 分块参数
CHUNK_SIZE = 400  # 每个块大约400字
OVERLAP = 100     # 相邻块重叠100字

def load_data(file_path):
    """读取清洗后的数据"""
    documents = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            documents.append(json.loads(line))
    return documents

def sliding_window_splitter(text, chunk_size, overlap):
    """
    简单的滑动窗口切分器
    """
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        
        # 如果已经到了末尾，结束
        if end >= text_len:
            break
            
        # 下一个块的起点 = 当前块起点 + 步长 (chunk_size - overlap)
        start += (chunk_size - overlap)
        
    return chunks


def make_chunk_id(source_file: str, page_num: int, chunk_index: int, chunk_text: str) -> str:
    key = f"{source_file}||{page_num}||{chunk_index}||{len(chunk_text)}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()

def build_knowledge_base():
    # 1. 初始化模型
    print(f"正在加载模型: {MODEL_NAME} ...")
    print(f"HF_HOME={os.environ['HF_HOME']}")
    print(f"SENTENCE_TRANSFORMERS_HOME={os.environ['SENTENCE_TRANSFORMERS_HOME']}")
    st_device = os.getenv("ST_DEVICE")
    # 如果下载慢，可以先手动下载模型到本地文件夹，然后填本地路径
    model = SentenceTransformer(MODEL_NAME, device=st_device)
    print(f"模型加载完成，device={model.device}")
    
    # 2. 初始化 ChromaDB
    print("初始化向量数据库...")
    client = chromadb.PersistentClient(path=DB_PATH)

    # 默认支持断点续跑：不删除 collection。需要清空时设置环境变量 RESET_COLLECTION=1
    if os.getenv("RESET_COLLECTION") == "1":
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        collection = client.create_collection(name=COLLECTION_NAME)
    else:
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
    
    # 3. 加载数据
    docs = load_data(INPUT_FILE)
    print(f"加载了 {len(docs)} 个原始文档页面")
    
    # 仅处理前 10 个文档用于测试（排查问题后可以删除这行）
    if os.getenv("TEST_MODE") == "1":
        docs = docs[:10]
        print(f"TEST_MODE: 仅处理前 {len(docs)} 个文档")
    
    # 4. 处理并入库
    batch_size = int(os.getenv("ST_BATCH_SIZE", "32"))
    print(f"batch_size={batch_size}")
    batch_ids = []
    batch_documents = []
    batch_metadatas = []
    batch_embeddings = []
    
    global_id_counter = 0
    
    print("开始分块并向量化...")
    for doc in tqdm(docs, desc="文档", unit="doc"):
        source_file = doc.get('source', 'unknown')
        page_num = doc.get('page', 0)
        original_text = doc.get('text', '')
        
        # 文本分块
        chunks = sliding_window_splitter(original_text, CHUNK_SIZE, OVERLAP)
        
        for chunk_index, chunk in enumerate(chunks):
            if len(chunk) < 20: continue # 忽略太短的碎片
            
            # 准备入库数据
            batch_documents.append(chunk)
            batch_metadatas.append({
                "source": source_file, 
                "page": page_num,
                "chunk_index": chunk_index,
            })
            batch_ids.append(make_chunk_id(source_file, page_num, chunk_index, chunk))
            global_id_counter += 1
            
            # 批量处理：当积攒到一定数量时，统一调用模型计算向量并写入DB
            if len(batch_documents) >= batch_size:
                try:
                    # BGE 对文档编码不需要特殊指令，直接 encode
                    t0 = time.time()
                    embeddings = model.encode(
                        batch_documents,
                        normalize_embeddings=True,
                        batch_size=batch_size,
                        show_progress_bar=False,
                    )
                    tqdm.write(f"encode {len(batch_documents)} chunks 用时 {time.time() - t0:.1f}s")
                    
                    t0 = time.time()
                    tqdm.write(f"准备 upsert {len(batch_documents)} chunks...")
                    collection.upsert(
                        ids=batch_ids,
                        embeddings=embeddings.tolist(), # Chroma需要list格式
                        metadatas=batch_metadatas,
                        documents=batch_documents
                    )
                    tqdm.write(f"upsert 完成，用时 {time.time() - t0:.1f}s")
                    
                    # 清空缓冲区
                    batch_ids = []
                    batch_documents = []
                    batch_metadatas = []
                except Exception as e:
                    tqdm.write(f"批量处理出错: {e}")
                    import traceback
                    traceback.print_exc()
                    raise
    
    # 处理剩余的数据
    if batch_documents:
        try:
            t0 = time.time()
            embeddings = model.encode(
                batch_documents,
                normalize_embeddings=True,
                batch_size=batch_size,
                show_progress_bar=False,
            )
            tqdm.write(f"encode {len(batch_documents)} chunks 用时 {time.time() - t0:.1f}s")
            
            t0 = time.time()
            collection.upsert(
                ids=batch_ids,
                embeddings=embeddings.tolist(),
                metadatas=batch_metadatas,
                documents=batch_documents
            )
            tqdm.write(f"upsert {len(batch_documents)} chunks 用时 {time.time() - t0:.1f}s")
        except Exception as e:
            print(f"处理剩余数据出错: {e}")
            import traceback
            traceback.print_exc()
            raise
        
    print(f"完成！共存入 {global_id_counter} 个文本块到 {DB_PATH}")

if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"错误：找不到 {INPUT_FILE}，请先运行步骤一。")
    else:
        build_knowledge_base()