"""
诊断脚本 - 分析检索准确性问题
随机抽样一些问题，展示详细的检索结果和分析
"""
import pandas as pd
from retrival import KnowledgeRetriever
import random

def analyze_question(retriever, question_id, question_text, verbose=True):
    """
    分析单个问题的检索情况
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"问题ID: {question_id}")
        print(f"问题: {question_text}")
        print(f"{'='*80}")
    
    # 检索（启用重排序）
    results = retriever.search(question_text, k=10, return_embedding=True, use_rerank=True)
    
    if not results['documents'][0]:
        print("❌ 未找到任何结果")
        return None
    
    # 显示所有候选结果
    docs = results['documents'][0]
    scores = results['distances'][0]
    metas = results['metadatas'][0]
    rerank_info = results.get('rerank_info', [])
    
    if verbose:
        print(f"\n找到 {len(docs)} 个候选结果（已重排序）:\n")
        for i, (doc, score, meta) in enumerate(zip(docs, scores, metas)):
            print(f"【结果 #{i+1}】综合得分: {score:.4f}")
            print(f"  来源: {meta.get('source', '未知')} (第{meta.get('page', '?')}页)")
            print(f"  长度: {len(doc)} 字")
            
            # 显示重排序特征分数
            if i < len(rerank_info):
                features = rerank_info[i]
                print(f"  特征分数: 向量={features['vec']:.3f} | 关键词={features['keyword']:.3f} | 长度={features['length']:.3f} | 位置={features['position']:.3f}")
            
            print(f"  内容预览: {doc[:120]}...")
            print(f"  {'  ' + '-'*70}")
            
            # 分析相似度区间（调整为重排序后的得分）
            if score > 0.65:
                quality = "🟢 极高相关"
            elif score > 0.50:
                quality = "🟡 高相关"
            elif score > 0.40:
                quality = "🟠 中等相关"
            else:
                quality = "🔴 低相关"
            print(f"  质量评估: {quality}\n")
    
    # 分析得分分布
    score_gap = scores[0] - scores[1] if len(scores) > 1 else 0
    
    analysis = {
        'question_id': question_id,
        'question': question_text,
        'best_score': scores[0],
        'score_gap': score_gap,
        'num_high_quality': sum(1 for s in scores if s > 0.5),
        'num_candidates': len(scores),
        'answer_length': len(docs[0]),
        'all_scores': scores
    }
    
    if verbose:
        print(f"\n📊 分析:")
        print(f"  最高得分(重排序后): {scores[0]:.4f}")
        print(f"  与第2名差距: {score_gap:.4f}")
        print(f"  高质量结果数(>0.5): {analysis['num_high_quality']}")
        
        if scores[0] < 0.4:
            print(f"  ⚠️  警告: 最高得分过低，可能无法找到准确答案")
        elif score_gap < 0.05:
            print(f"  ⚠️  提示: 多个结果得分接近，已通过重排序优化")
        else:
            print(f"  ✅ 最佳答案较为明确")
    
    return analysis

def diagnose_dataset(question_file, sample_size=5):
    """
    随机抽样分析数据集
    """
    print("="*80)
    print("检索准确性诊断工具")
    print("="*80)
    
    # 读取问题
    df = pd.read_csv(question_file)
    if 'ques_id' in df.columns:
        df.rename(columns={'ques_id': 'id'}, inplace=True)
    
    print(f"\n数据集: {question_file}")
    print(f"总问题数: {len(df)}")
    print(f"随机抽样: {sample_size} 个问题\n")
    
    # 初始化检索器
    print("初始化检索器...")
    retriever = KnowledgeRetriever()
    
    # 随机抽样
    sample_indices = random.sample(range(len(df)), min(sample_size, len(df)))
    
    all_analyses = []
    for idx in sample_indices:
        row = df.iloc[idx]
        analysis = analyze_question(retriever, row['id'], row['question'], verbose=True)
        if analysis:
            all_analyses.append(analysis)
        
        input("\n按Enter继续下一个问题...")
    
    # 总结统计
    print(f"\n{'='*80}")
    print("总体统计")
    print(f"{'='*80}")
    
    avg_best_score = sum(a['best_score'] for a in all_analyses) / len(all_analyses)
    avg_gap = sum(a['score_gap'] for a in all_analyses) / len(all_analyses)
    low_quality_count = sum(1 for a in all_analyses if a['best_score'] < 0.5)
    
    print(f"平均最高得分: {avg_best_score:.4f}")
    print(f"平均得分差距: {avg_gap:.4f}")
    print(f"低质量检索数(<0.4): {low_quality_count}/{len(all_analyses)}")
    
    print(f"\n建议:")
    if avg_best_score < 0.4:
        print("  ❌ 整体得分偏低，可能原因:")
        print("     1. 向量数据库可能未包含相关文档")
        print("     2. 分块策略可能不合理（块太小或太大）")
        print("     3. 问题表述与文档内容差异较大")
    elif avg_gap < 0.08:
        print("  ⚠️  候选答案得分接近")
        print("     ✅ 已启用重排序机制进行优化")
        print("     建议：查看重排序特征分数，调整权重")
    else:
        print("  ✅ 检索质量总体良好（已启用重排序）")
        print("     建议：查看具体问题的答案内容是否符合预期")

def interactive_test():
    """
    交互式测试
    """
    print("="*80)
    print("交互式检索测试")
    print("="*80)
    
    retriever = KnowledgeRetriever()
    
    while True:
        question = input("\n请输入测试问题（输入q退出）: ").strip()
        if question.lower() == 'q':
            break
        if not question:
            continue
        
        analyze_question(retriever, "test", question, verbose=True)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='检索准确性诊断工具')
    parser.add_argument('--mode', choices=['sample', 'interactive'], default='sample',
                       help='运行模式: sample=抽样分析, interactive=交互测试')
    parser.add_argument('--dataset', type=str, 
                       default='基于运营商文本数据的知识库检索/数据集/a榜数据集/A_question.csv',
                       help='问题集文件路径')
    parser.add_argument('--sample-size', type=int, default=5,
                       help='抽样数量')
    
    args = parser.parse_args()
    
    if args.mode == 'sample':
        diagnose_dataset(args.dataset, args.sample_size)
    else:
        interactive_test()
