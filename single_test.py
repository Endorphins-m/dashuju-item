"""
单问题测试 - 快速验证优化效果
"""
import sys
sys.path.insert(0, '.')

from retrival import KnowledgeRetriever, get_best_answer

print("初始化...")
retriever = KnowledgeRetriever()

question = "如何办理5G套餐？"
print(f"\n问题: {question}\n")

# 测试
results = retriever.search(question, k=10, use_rerank=True)
best, _ = get_best_answer(results)

print(f"得分: {best['score']:.4f}")
print(f"策略: {best.get('strategy', 'N/A')}")
if 'rerank_features' in best:
    print(f"特征: {best['rerank_features']}")
print(f"\n答案:\n{best['answer'][:300]}...")
