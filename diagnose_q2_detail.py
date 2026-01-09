from retrival import KnowledgeRetriever, extract_time_entities
import re

# 初始化检索器
print("初始化检索器...")
retriever = KnowledgeRetriever()

# 测试问题2
query = "告诉我2022年联通产业互联网收入的同比增长速度。"
print(f"\n{'='*70}")
print(f"查询: {query}")
print(f"{'='*70}")

# 提取查询特征
query_time = extract_time_entities(query)
print(f"\n查询时间: {query_time['years']}")
print(f"查询关键词: 产业互联网, 收入, 同比增长")

# 执行检索
print(f"\n执行向量检索 (TOP_K=20)...")
results = retriever.search(query, k=20)

# 显示结果
print(f"\n{'='*70}")
print(f"检索结果 (重排序后):")
print(f"{'='*70}")

docs = results['documents'][0]
metas = results['metadatas'][0]
scores = results['distances'][0]

for i, (doc, meta, score) in enumerate(zip(docs[:10], metas[:10], scores[:10]), 1):
    source = meta.get('source', 'N/A')
    page = meta.get('page', 'N/A')
    
    # 检查是否包含29%
    has_29 = '29%' in doc or ('29' in doc and '增长' in doc and '产业互联网' in doc)
    has_industry_internet = '产业互联网' in doc
    
    print(f"\n[{i}] 得分: {score:.4f} | {source} 第{page}页")
    print(f"    关键词: 产业互联网={has_industry_internet}, 29%={has_29}")
    print(f"    内容: {doc[:150]}...")
    
    # 高亮最佳答案
    if has_29 and has_industry_internet:
        print(f"    >>> [最佳答案候选!] <<<")

print(f"\n{'='*70}")
print("分析结论:")
print(f"{'='*70}")

# 检查Top10中是否有29%答案
best_found = False
for i, doc in enumerate(docs[:10], 1):
    if '29%' in doc or ('29' in doc and '增长' in doc and '产业互联网' in doc):
        if '产业互联网' in doc:
            print(f"[OK] 最佳答案在Top {i}位置")
            best_found = True
            break

if not best_found:
    print(f"[WARN] 最佳答案不在Top 10，可能在Top 20中或未被检索到")
    # 检查Top 20
    for i, doc in enumerate(docs, 1):
        if '29%' in doc or ('29' in doc and '增长' in doc and '产业互联网' in doc):
            if '产业互联网' in doc:
                print(f"       实际位置: Top {i}")
                break
