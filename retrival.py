from sentence_transformers import SentenceTransformer
import os
import json
import faiss
import numpy as np
import re

# ================= 配置参数 =================
DB_PATH = "./vector_db"             
MODEL_NAME = os.getenv("ST_MODEL_NAME", "BAAI/bge-large-zh-v1.5")
TOP_K = 20  # 增加到20，扩大候选池
RETURN_EMBEDDING = True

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

# ================= 时间匹配功能 =================
def extract_time_entities(text):
    """从文本中提取时间实体（年份、季度、半年等）"""
    entities = {"years": [], "quarters": [], "half_years": []}
    
    # 提取年份（2000-2099）
    year_pattern = r'(20\d{2})年?'
    years = re.findall(year_pattern, text)
    entities["years"] = sorted(set([int(y) for y in years]))
    
    # 提取季度
    quarter_patterns = [r'第([一二三四1-4])季度', r'Q([1-4])']
    for pattern in quarter_patterns:
        quarters = re.findall(pattern, text)
        for q in quarters:
            if q in ['一', '1']: entities["quarters"].append('Q1')
            elif q in ['二', '2']: entities["quarters"].append('Q2')
            elif q in ['三', '3']: entities["quarters"].append('Q3')
            elif q in ['四', '4']: entities["quarters"].append('Q4')
    entities["quarters"] = sorted(set(entities["quarters"]))
    
    # 提取半年
    if re.search(r'上半年|前半年', text):
        entities["half_years"].append('H1')
    if re.search(r'下半年|后半年', text):
        entities["half_years"].append('H2')
    
    return entities

def calculate_time_match_score(query_time, doc_time):
    """计算时间匹配分数（0-1）"""
    if not any([query_time['years'], query_time['quarters'], query_time['half_years']]):
        return 0.5  # 查询无时间要求，中性分数
    
    if not any([doc_time['years'], doc_time['quarters'], doc_time['half_years']]):
        return 0.3  # 文档无时间信息，低分
    
    score, weight_sum = 0.0, 0.0
    
    # 年份匹配最重要（权重1.0）
    if query_time['years']:
        weight_sum += 1.0
        if doc_time['years'] and (set(query_time['years']) & set(doc_time['years'])):
            score += 1.0
        elif doc_time['years']:
            score += 0.0  # 年份不匹配给0分
        else:
            score += 0.2
    
    # 季度匹配（权重0.8）
    if query_time['quarters']:
        weight_sum += 0.8
        if doc_time['quarters'] and (set(query_time['quarters']) & set(doc_time['quarters'])):
            score += 0.8
        else:
            score += 0.3
    
    # 半年匹配（权重0.7）
    if query_time['half_years']:
        weight_sum += 0.7
        if doc_time['half_years'] and (set(query_time['half_years']) & set(doc_time['half_years'])):
            score += 0.7
        else:
            score += 0.3
    
    return score / weight_sum if weight_sum > 0 else 0.5

class KnowledgeRetriever:
    def __init__(self):
        print(f"1. 正在加载模型: {MODEL_NAME} ...")
        print(f"   HF_HOME={os.environ['HF_HOME']}")
        st_device = os.getenv("ST_DEVICE")
        self.model = SentenceTransformer(MODEL_NAME, device=st_device)
        print(f"   模型加载完成，device={self.model.device}")
        
        print(f"2. 加载向量数据库: {DB_PATH} ...")
        if not os.path.exists(DB_PATH):
            raise FileNotFoundError(f"找不到数据库文件夹 {DB_PATH}")
        
        index_path = os.path.join(DB_PATH, "faiss.index")
        chunks_path = os.path.join(DB_PATH, "chunks.json")
        
        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            raise FileNotFoundError(f"找不到索引文件，请先运行 handle_faiss.py")
        
        self.index = faiss.read_index(index_path)
        self.chunks = []
        self.metadatas = []
        with open(chunks_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                self.chunks.append(data['text'])
                self.metadatas.append(data['metadata'])
        
        print(f"   数据库加载成功！共 {len(self.chunks)} 个文本块")

    def get_query_embedding(self, query):
        instruction = "为这个句子生成表示以用于检索相关文章："
        return self.model.encode(instruction + query, normalize_embeddings=True)

    def search(self, query, k=TOP_K, return_embedding=RETURN_EMBEDDING):
        query_vec = self.get_query_embedding(query)
        query_vec_np = np.array([query_vec], dtype='float32')
        scores, indices = self.index.search(query_vec_np, k)
        
        results = {
            'documents': [[self.chunks[i] for i in indices[0]]],
            'metadatas': [[self.metadatas[i] for i in indices[0]]],
            'distances': [scores[0].tolist()],
            'indices': [indices[0].tolist()]
        }
        
        if return_embedding:
            retrieved_embeddings = []
            for idx in indices[0]:
                emb = self.index.reconstruct(int(idx))
                retrieved_embeddings.append(emb.tolist())
            results['embeddings'] = [retrieved_embeddings]
        
        # 时间过滤和重排序
        results = self._apply_time_filter_and_rerank(query, results)
        
        return results
    
    def _apply_time_filter_and_rerank(self, query, results):
        """应用时间过滤和重排序"""
        if not results['documents'] or not results['documents'][0]:
            return results
        
        docs = results['documents'][0]
        metas = results['metadatas'][0]
        scores = results['distances'][0]
        
        # 提取查询时间实体
        query_time = extract_time_entities(query)
        has_year_req = len(query_time['years']) > 0
        
        # 候选列表
        candidates = []
        
        for i, (doc, meta, score) in enumerate(zip(docs, metas, scores)):
            doc_time = extract_time_entities(doc)
            
            # 硬过滤：如果查询要求特定年份，文档有年份但不匹配，跳过
            if has_year_req and doc_time['years']:
                if not (set(query_time['years']) & set(doc_time['years'])):
                    continue
            
            # 计算综合分数
            vec_score = max(0, min(1, score))
            time_score = calculate_time_match_score(query_time, doc_time)
            
            # 关键词匹配（增强版 + 精确匹配加成）
            query_words = set(re.findall(r'[\u4e00-\u9fa5]+', query))
            doc_words = set(re.findall(r'[\u4e00-\u9fa5]+', doc))
            
            # 基础匹配分数
            base_match = len(query_words & doc_words) / len(query_words) if query_words else 0
            
            # 核心业务术语加权
            core_terms = ['产业互联网', '宽带', '5G', '移动', '固网', '云计算', '大数据', 
                         '物联网', '收入', '增长', '用户', 'ARPU', 'IDC', '联通云']
            term_bonus = 0
            for term in core_terms:
                if term in query and term in doc:
                    term_bonus += 0.1
            
            # 精确短语匹配加成（如果查询中的3字以上短语在文档中完整出现）
            phrase_bonus = 0
            for i in range(len(query) - 2):
                phrase = query[i:i+3]
                if len(re.findall(r'[\u4e00-\u9fa5]', phrase)) == 3 and phrase in doc:
                    phrase_bonus += 0.05
            
            keyword_score = min(1.0, base_match + term_bonus + min(0.2, phrase_bonus))
            
            # 长度适中性
            doc_len = len(doc)
            if 200 <= doc_len <= 500:
                length_score = 1.0
            elif doc_len < 200:
                length_score = 0.5 + (doc_len / 200) * 0.5
            else:
                length_score = max(0.3, 1.0 - (doc_len - 500) / 1000)
            
            # 综合得分（调整权重：关键词↑ 向量↓）
            final_score = (
                vec_score * 0.30 +       # 向量相似度 30% (降低)
                keyword_score * 0.35 +   # 关键词匹配 35% (提升！)
                time_score * 0.25 +      # 时间匹配 25%
                length_score * 0.10      # 长度适中性 10%
            )
            
            candidates.append({
                'doc': doc,
                'meta': meta,
                'score': score,
                'final_score': final_score
            })
        
        # 按综合得分排序
        candidates.sort(key=lambda x: x['final_score'], reverse=True)
        
        # 重构results
        if candidates:
            results['documents'] = [[c['doc'] for c in candidates]]
            results['metadatas'] = [[c['meta'] for c in candidates]]
            results['distances'] = [[c['final_score'] for c in candidates]]
        else:
            # 如果过滤后无结果，返回原始结果（避免无答案）
            pass
        
        return results

def format_result(results):
    if not results['documents']:
        return "没有找到相关结果。"
        
    output = ""
    docs = results['documents'][0]
    metas = results['metadatas'][0]
    scores = results['distances'][0]
    
    for i, (doc, meta, score) in enumerate(zip(docs, metas, scores)):
        source = meta.get('source', '未知文件')
        page = meta.get('page', '未知页码')
        doc_len = len(doc)
        
        output += f"\n=== 结果 #{i+1} (相似度: {score:.4f}) ===\n"
        output += f"来源: {source} (第 {page} 页) | 长度: {doc_len} 字\n"
        output += f"内容: {doc}\n"
        output += "-" * 30 + "\n"
        
    return output

def get_best_answer(results, max_length=None):
    if not results['documents'] or not results['documents'][0]:
        return None, None
    
    docs = results['documents'][0]
    scores = results['distances'][0]
    metas = results['metadatas'][0]
    
    embedding = None
    if 'embeddings' in results and results['embeddings'][0]:
        embedding = results['embeddings'][0][0]
    
    best_idx = 0
    best_doc = docs[best_idx]
    best_meta = metas[best_idx]
    
    if max_length and len(best_doc) > max_length:
        best_doc = best_doc[:max_length]
    
    return {
        'answer': best_doc,
        'embedding': embedding,
        'score': scores[best_idx],
        'metadata': best_meta,
        'length': len(best_doc)
    }, results

if __name__ == "__main__":
    try:
        retriever = KnowledgeRetriever()
        print("\n=== 运营商知识库检索系统启动 ===")
        print("输入 'q' 或 'exit' 退出程序")
        print("输入 'mode' 切换显示模式\n")
        
        show_all = True
        
        while True:
            user_query = input("请输入问题 (或输入 'mode' 切换显示模式): ").strip()
            if user_query.lower() in ['q', 'exit']:
                break
            if user_query.lower() == 'mode':
                show_all = not show_all
                print(f"已切换到 {'显示所有结果' if show_all else '仅显示最佳答案'} 模式\n")
                continue
            if not user_query:
                continue
                
            print(f"正在检索: {user_query} ...")
            results = retriever.search(user_query)
            
            if show_all:
                print(format_result(results))
            else:
                best, _ = get_best_answer(results)
                if best:
                    print(f"\n最佳答案 (相似度: {best['score']:.4f}, 长度: {best['length']} 字):")
                    print(f"来源: {best['metadata'].get('source', '未知')} (第 {best['metadata'].get('page', '?')} 页)")
                    print(f"内容: {best['answer']}\n")
                else:
                    print("未找到合适的答案\n")
            
    except Exception as e:
        print(f"\n发生错误: {e}")
        import traceback
        traceback.print_exc()
