"""测试优化后的检索效果，重点验证问题2的准确性"""
from retrival import KnowledgeRetriever
import json

# 测试问题
test_questions = [
    "告诉我2022年联通产业互联网收入的同比增长速度。",
    "2022年联通在\"大联接\"和\"大数据\"业务上取得了什么成果？",
    "根据年度报告，2022年中国联通在向数字科技领军企业转变的过程中实现了哪些维度的转型升级？"
]

print("=" * 80)
print("测试优化后的检索系统")
print("=" * 80)

retriever = KnowledgeRetriever()

for i, question in enumerate(test_questions, 1):
    print(f"\n{'='*80}")
    print(f"问题 {i}: {question}")
    print('='*80)
    
    # 检索
    results = retriever.search(question, k=5, use_rerank=True)
    
    # 显示Top-3结果
    docs = results['documents'][0]
    scores = results['distances'][0]
    metas = results['metadatas'][0]
    
    for j in range(min(3, len(docs))):
        print(f"\n--- 结果 #{j+1} (得分: {scores[j]:.4f}) ---")
        print(f"来源: {metas[j].get('source', 'Unknown')} 第{metas[j].get('page', '?')}页")
        print(f"长度: {len(docs[j])} 字")
        
        # 显示重排序特征（如果有）
        if 'rerank_info' in results and j < len(results['rerank_info']):
            features = results['rerank_info'][j]
            print(f"特征分数: 向量={features.get('vec', 0):.3f}, 关键词={features.get('keyword', 0):.3f}, "
                  f"时间={features.get('time', 0):.3f}, 长度={features.get('length', 0):.3f}")
        
        # 显示答案片段
        preview = docs[j][:200] + "..." if len(docs[j]) > 200 else docs[j]
        print(f"内容预览: {preview}")
    
    print("\n" + "="*80)

print("\n测试完成！")
