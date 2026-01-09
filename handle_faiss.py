import json
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import os
import time
import hashlib
import numpy as np
import faiss
import re

# ================= 配置参数 =================
INPUT_FILE = "parsed_data.jsonl"    # 第一步生成的文件
DB_PATH = "./vector_db"             # 向量数据库存储路径
MODEL_NAME = os.getenv("ST_MODEL_NAME", "BAAI/bge-large-zh-v1.5")

# 分块参数
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))  # 减小到300字，更精准的文本块
OVERLAP = int(os.getenv("OVERLAP", "50"))     # 减小重叠到50字，避免冗余

# HuggingFace缓存设置
if os.path.exists("C:\\hf_cache\\sbert\\models--BAAI--bge-large-zh-v1.5"):
    _DEFAULT_HF_HOME = "C:\\hf_cache"
else:
    _DEFAULT_HF_HOME = os.path.abspath("./hf_cache")
HF_HOME = os.getenv("HF_HOME", _DEFAULT_HF_HOME)
os.environ.setdefault("HF_HOME", HF_HOME)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(HF_HOME, "hub"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", os.path.join(HF_HOME, "sbert"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

def load_data(file_path):
    """读取清洗后的数据，并进行二次清洗"""
    documents = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            text = data.get('text', '')
            if text:
                # 再次执行清洗，确保没有换行符截断句子的问题
                text = text.strip()
                # 替换连续的空白符为一个空格
                text = re.sub(r'\s+', ' ', text)
                # 去除中文之间的空格
                text = re.sub(r'(?<=[\u4e00-\u9fa5])\s+(?=[\u4e00-\u9fa5])', '', text)
                data['text'] = text
                
            documents.append(data)
    return documents

def sliding_window_splitter(text, chunk_size, overlap):
    """
    改进的分块策略：按句子完整性切分，并支持 overlap
    """
    if not text:
        return []
        
    # 1. 先按句号、问号、感叹号切分句子
    sentences = re.split(r'([？！。])', text)
    
    # 重新组合句子（保留标点符号）
    real_sentences = []
    for i in range(0, len(sentences) - 1, 2):
        if i + 1 < len(sentences):
            real_sentences.append(sentences[i] + sentences[i + 1])
        else:
            real_sentences.append(sentences[i])
    
    # 处理最后一个可能没有标点的部分
    if len(sentences) % 2 == 1 and sentences[-1].strip():
        real_sentences.append(sentences[-1])
    
    # 过滤掉空句子
    real_sentences = [s.strip() for s in real_sentences if s.strip()]
    
    if not real_sentences:
        # 如果没有找到句子分隔符，使用简单的滑动窗口
        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + chunk_size, text_len)
            chunks.append(text[start:end])
            if end >= text_len:
                break
            start += (chunk_size - overlap)
        return chunks
    
    # 2. 基于句子的智能分块
    chunks = []
    i = 0
    
    while i < len(real_sentences):
        current_chunk = []
        current_len = 0
        
        # 从当前位置开始，尽可能多地添加完整句子
        while i < len(real_sentences):
            sent = real_sentences[i]
            sent_len = len(sent)
            
            # 如果单个句子超过 chunk_size，强制切分
            if sent_len > chunk_size:
                # 先保存已有的块
                if current_chunk:
                    chunks.append("".join(current_chunk))
                    current_chunk = []
                    current_len = 0
                
                # 强制切分长句
                for j in range(0, sent_len, chunk_size - overlap):
                    chunks.append(sent[j:j + chunk_size])
                
                i += 1
                continue
            
            # 检查添加当前句子是否会超过限制
            if current_len + sent_len <= chunk_size:
                current_chunk.append(sent)
                current_len += sent_len
                i += 1
            else:
                # 当前块已满，保存并开始新块
                break
        
        # 保存当前块
        if current_chunk:
            chunks.append("".join(current_chunk))
            
            # 如果还有更多句子，回退以创建 overlap
            if i < len(real_sentences) and overlap > 0:
                # 计算需要回退多少个句子以满足 overlap
                overlap_len = 0
                back_count = 0
                for j in range(len(current_chunk) - 1, -1, -1):
                    if overlap_len + len(current_chunk[j]) <= overlap:
                        overlap_len += len(current_chunk[j])
                        back_count += 1
                    else:
                        break
                
                # 回退索引
                i = max(i - back_count, i - len(current_chunk) + 1)  # 至少保证进度
    
    return chunks

def build_knowledge_base():
    # 1. 初始化模型
    print(f"正在加载模型: {MODEL_NAME} ...")
    print(f"HF_HOME={os.environ['HF_HOME']}")
    print(f"SENTENCE_TRANSFORMERS_HOME={os.environ['SENTENCE_TRANSFORMERS_HOME']}")
    st_device = os.getenv("ST_DEVICE")
    model = SentenceTransformer(MODEL_NAME, device=st_device)
    print(f"模型加载完成，device={model.device}")
    
    # 2. 加载数据
    docs = load_data(INPUT_FILE)
    print(f"加载了 {len(docs)} 个原始文档页面")
    
    if os.getenv("TEST_MODE") == "1":
        docs = docs[:10]
        print(f"TEST_MODE: 仅处理前 {len(docs)} 个文档")
    
    # 3. 准备存储
    os.makedirs(DB_PATH, exist_ok=True)
    batch_size = int(os.getenv("ST_BATCH_SIZE", "32"))
    print(f"batch_size={batch_size}")
    
    all_chunks = []
    all_metadatas = []
    
    print("开始分块...")
    for doc in tqdm(docs, desc="文档", unit="doc"):
        source_file = doc.get('source', 'unknown')
        page_num = doc.get('page', 0)
        original_text = doc.get('text', '')
        
        chunks = sliding_window_splitter(original_text, CHUNK_SIZE, OVERLAP)
        
        for chunk_index, chunk in enumerate(chunks):
            if len(chunk) < 20:
                continue
            
            all_chunks.append(chunk)
            all_metadatas.append({
                "source": source_file,
                "page": page_num,
                "chunk_index": chunk_index,
            })
    
    print(f"总共 {len(all_chunks)} 个文本块")
    
    # 4. 批量编码
    print("开始向量化...")
    all_embeddings = []
    
    for i in tqdm(range(0, len(all_chunks), batch_size), desc="编码", unit="batch"):
        batch_texts = all_chunks[i:i+batch_size]
        t0 = time.time()
        embeddings = model.encode(
            batch_texts,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=False,
        )
        all_embeddings.append(embeddings)
        print(f"  batch {i//batch_size + 1}: encode {len(batch_texts)} chunks, 用时 {time.time() - t0:.1f}s")
    
    # 5. 合并并保存
    all_embeddings = np.vstack(all_embeddings).astype('float32')
    print(f"向量矩阵 shape: {all_embeddings.shape}")
    
    # 创建 FAISS 索引
    dimension = all_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner Product (因为已normalize，等价于cosine)
    index.add(all_embeddings)
    
    # 保存
    faiss.write_index(index, os.path.join(DB_PATH, "faiss.index"))
    
    with open(os.path.join(DB_PATH, "chunks.json"), 'w', encoding='utf-8') as f:
        for chunk, meta in zip(all_chunks, all_metadatas):
            f.write(json.dumps({"text": chunk, "metadata": meta}, ensure_ascii=False) + '\n')
    
    print(f"完成！共存入 {len(all_chunks)} 个文本块到 {DB_PATH}")

if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"错误：找不到 {INPUT_FILE}，请先运行步骤一。")
    else:
        build_knowledge_base()
