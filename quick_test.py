"""
快速测试 - 检查几个典型问题的答案质量
"""
from retrival import KnowledgeRetriever, get_best_answer

# 测试问题集
test_questions = [
    "如何办理5G套餐？",
    "5G网络覆盖情况如何？",
    "流量套餐资费是多少？",
    "如何查询话费余额？",
]

print("初始化检索器...")
retriever = KnowledgeRetriever()

for q in test_questions:
    print(f"\n{'='*80}")
    print(f"问题: {q}")
    print(f"{'='*80}")
    
    # 原始检索
    results_no = retriever.search(q, k=5, use_rerank=False)
    best_no, _ = get_best_answer(results_no)
    
    # 重排序后
    results_re = retriever.search(q, k=5, use_rerank=True)
    best_re, _ = get_best_answer(results_re)
    
    print(f"\n原始Top-1 [相似度: {results_no['distances'][0][0]:.4f}]")
    print(f"  {best_no['answer'][:100]}...")
    
    print(f"\n重排序Top-1 [得分: {results_re['distances'][0][0]:.4f}]")
    if 'rerank_info' in results_re and results_re['rerank_info']:
        if isinstance(results_re['rerank_info'][0], dict) and 'status' in results_re['rerank_info'][0]:
            print(f"  状态: {results_re['rerank_info'][0]['status']}")
    print(f"  {best_re['answer'][:100]}...")
    
    is_same = best_no['answer'] == best_re['answer']
    print(f"\n结果: {'✅ 相同' if is_same else '🔄 已改变'}")
