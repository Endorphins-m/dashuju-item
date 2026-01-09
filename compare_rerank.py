"""
对比重排序前后的效果
"""
from retrival import KnowledgeRetriever

def compare_rerank(question):
    """
    对比重排序前后的结果
    """
    print(f"\n{'='*80}")
    print(f"测试问题: {question}")
    print(f"{'='*80}")
    
    retriever = KnowledgeRetriever()
    
    # 不使用重排序
    print(f"\n【原始向量检索 - 仅余弦相似度】")
    results_no_rerank = retriever.search(question, k=10, return_embedding=True, use_rerank=False)
    docs_no = results_no_rerank['documents'][0][:5]
    scores_no = results_no_rerank['distances'][0][:5]
    
    for i, (doc, score) in enumerate(zip(docs_no, scores_no)):
        print(f"\n#{i+1} | 相似度: {score:.4f} | 长度: {len(doc)}字")
        print(f"   {doc[:80]}...")
    
    # 使用重排序
    print(f"\n\n{'='*80}")
    print(f"【重排序后 - 多维度综合评分】")
    results_rerank = retriever.search(question, k=10, return_embedding=True, use_rerank=True)
    docs_re = results_rerank['documents'][0][:5]
    scores_re = results_rerank['distances'][0][:5]
    rerank_info = results_rerank['rerank_info'][:5]
    
    for i, (doc, score, features) in enumerate(zip(docs_re, scores_re, rerank_info)):
        print(f"\n#{i+1} | 综合得分: {score:.4f} | 长度: {len(doc)}字")
        print(f"   特征: 向量={features['vec']:.3f} | 关键词={features['keyword']:.3f} | 长度={features['length']:.3f} | 位置={features['position']:.3f}")
        print(f"   {doc[:80]}...")
    
    # 对比Top-1
    print(f"\n\n{'='*80}")
    print(f"【Top-1 对比】")
    print(f"\n原始检索:")
    print(f"  相似度: {scores_no[0]:.4f}")
    print(f"  长度: {len(docs_no[0])}字")
    print(f"  内容: {docs_no[0][:150]}...")
    
    print(f"\n重排序后:")
    print(f"  综合得分: {scores_re[0]:.4f}")
    print(f"  长度: {len(docs_re[0])}字")
    print(f"  内容: {docs_re[0][:150]}...")
    
    is_same = docs_no[0] == docs_re[0]
    print(f"\n结论: {'✅ 重排序未改变Top-1' if is_same else '🔄 重排序改变了Top-1（可能更准确）'}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        question = ' '.join(sys.argv[1:])
    else:
        # 默认测试问题
        question = "如何办理5G套餐？"
    
    compare_rerank(question)
