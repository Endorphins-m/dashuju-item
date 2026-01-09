import sys
sys.path.insert(0, r'C:\Users\20173\Desktop\大数据应用实践')

import importlib
import retrival
importlib.reload(retrival)

from retrival import search_documents, rerank_results

# 测试问题2
question = "告诉我2022年联通产业互联网收入的同比增长速度。"

print("=" * 60)
print(f"问题: {question}")
print("=" * 60)

# 执行检索
results = search_documents(question, k=10)
print(f"\n【向量检索结果】找到 {len(results['documents'][0])} 个文档")

# 执行重排序
reranked_results = rerank_results(question, results)

# 显示前5个重排序结果
print(f"\n【重排序Top5结果】")
for i, result in enumerate(reranked_results[:5], 1):
    print(f"\n--- Rank {i} ---")
    print(f"文档来源: {result['meta'].get('doc_source', 'N/A')}")
    print(f"最终分数: {result['final_score']:.4f}")
    
    print(f"特征分数:")
    print(f"  - 向量相似度: {result['features']['vec']:.4f} (权重35%)")
    print(f"  - 关键词匹配: {result['features']['keyword']:.4f} (权重25%)")
    print(f"  - 时间匹配: {result['features']['time']:.4f} (权重30%)")
    print(f"  - 长度适中性: {result['features']['length']:.4f} (权重10%)")
    
    # 显示文本片段
    text_preview = result['doc'][:200].replace('\n', ' ')
    print(f"文本预览: {text_preview}...")

print("\n" + "=" * 60)
