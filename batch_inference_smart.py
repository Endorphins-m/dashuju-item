"""
智能批量推理脚本 - 支持 A/B 榜，自动优化答案长度
根据评分公式的长度惩罚项，自动调整答案长度以获得更高分数
"""
import pandas as pd
import json
from retrival import KnowledgeRetriever, get_best_answer
from tqdm import tqdm
import os
import argparse

# ================= 评分公式中的长度惩罚参数 =================
# p_i = 1.0 if len_sub <= 1.5 * len_std
# p_i = 0.9 if 1.5 * len_std < len_sub <= 2.5 * len_std  
# p_i = 0.75 if len_sub > 2.5 * len_std
# 假设标准答案长度约为 300-400 字
ESTIMATED_STD_LENGTH = 350
LENGTH_THRESHOLD_1 = 1.5 * ESTIMATED_STD_LENGTH  # 525字
LENGTH_THRESHOLD_2 = 2.5 * ESTIMATED_STD_LENGTH  # 875字

def optimize_answer_length(answer, target_length=None):
    """
    优化答案长度，避免过长导致惩罚
    如果不指定 target_length，默认控制在第一档（≤1.5倍标准长度）
    """
    if target_length is None:
        target_length = int(LENGTH_THRESHOLD_1)
    
    if len(answer) <= target_length:
        return answer
    
    # 简单截断到目标长度
    # 更好的策略：在句号、问号、感叹号处截断
    truncated = answer[:target_length]
    
    # 尝试在最后一个句子结束符处截断
    for sep in ['。', '！', '？', '；', '\n']:
        last_sep = truncated.rfind(sep)
        if last_sep > target_length * 0.8:  # 至少保留80%
            return truncated[:last_sep + 1]
    
    return truncated

def process_questions_smart(input_file, output_file, optimize_length=True):
    """
    智能批量处理，支持答案长度优化
    """
    print(f"读取问题集: {input_file}")
    df = pd.read_csv(input_file)
    
    # 兼容不同的列名
    if 'ques_id' in df.columns:
        df.rename(columns={'ques_id': 'id'}, inplace=True)
    
    print(f"共 {len(df)} 个问题需要处理\n")
    
    # 初始化检索器
    print("初始化知识库检索器...")
    retriever = KnowledgeRetriever()
    print()
    
    # 准备结果列表
    results = []
    length_stats = {'original': [], 'optimized': []}
    
    # 批量处理
    print("开始批量检索...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="处理问题"):
        question_id = row['id']
        question_text = row['question']
        
        try:
            # 检索（使用retrival.py中的TOP_K配置）
            search_results = retriever.search(question_text, return_embedding=True)
            
            # 获取最佳答案
            best, _ = get_best_answer(search_results)
            
            if best:
                original_answer = best['answer']
                original_length = len(original_answer)
                
                # 优化答案长度
                if optimize_length:
                    optimized_answer = optimize_answer_length(original_answer)
                    optimized_length = len(optimized_answer)
                else:
                    optimized_answer = original_answer
                    optimized_length = original_length
                
                embedding = best['embedding']
                score = best['score']
                
                # 统计长度变化
                length_stats['original'].append(original_length)
                length_stats['optimized'].append(optimized_length)
                
                # 将 embedding 转换为字符串格式
                embedding_str = json.dumps(embedding)
                
                results.append({
                    'ques_id': question_id,
                    'question': question_text,
                    'answer': optimized_answer,
                    'embedding': embedding_str,
                    'score': score,
                    'original_length': original_length,
                    'optimized_length': optimized_length,
                    'length_penalty': get_length_penalty(optimized_length)
                })
            else:
                # 未找到答案
                print(f"\n警告: 问题 {question_id} 未找到答案")
                embedding_dim = 1024
                zero_embedding = [0.0] * embedding_dim
                results.append({
                    'ques_id': question_id,
                    'question': question_text,
                    'answer': '',
                    'embedding': json.dumps(zero_embedding),
                    'score': 0.0,
                    'original_length': 0,
                    'optimized_length': 0,
                    'length_penalty': 1.0
                })
        
        except Exception as e:
            print(f"\n错误: 处理问题 {question_id} 时出错: {e}")
            import traceback
            traceback.print_exc()
            embedding_dim = 1024
            zero_embedding = [0.0] * embedding_dim
            results.append({
                'ques_id': question_id,
                'question': question_text,
                'answer': '',
                'embedding': json.dumps(zero_embedding),
                'score': 0.0,
                'original_length': 0,
                'optimized_length': 0,
                'length_penalty': 1.0
            })
    
    # 转换为 DataFrame
    result_df = pd.DataFrame(results)
    
    # 生成提交文件（必须包含 ques_id, question, answer, embedding 四列）
    submission_df = result_df[['ques_id', 'question', 'answer', 'embedding']]
    submission_df.to_csv(output_file, index=False, encoding='utf-8')
    
    # 生成详细分析文件
    detail_file = output_file.replace('.csv', '_detail.csv')
    result_df.to_csv(detail_file, index=False, encoding='utf-8')
    
    # 打印统计信息
    print_statistics(result_df, length_stats, optimize_length)
    
    return result_df

def get_length_penalty(length):
    """
    根据评分公式计算长度惩罚系数
    """
    if length <= LENGTH_THRESHOLD_1:
        return 1.0
    elif length <= LENGTH_THRESHOLD_2:
        return 0.9
    else:
        return 0.75

def print_statistics(result_df, length_stats, optimized):
    """
    打印详细统计信息
    """
    print(f"\n{'='*70}")
    print("处理完成！")
    print(f"{'='*70}")
    
    print(f"\n基本统计:")
    print(f"  总问题数: {len(result_df)}")
    print(f"  有答案数: {(result_df['optimized_length'] > 0).sum()}")
    print(f"  空答案数: {(result_df['optimized_length'] == 0).sum()}")
    print(f"  平均相似度: {result_df['score'].mean():.4f}")
    
    if optimized:
        import numpy as np
        print(f"\n长度优化效果:")
        print(f"  优化前平均长度: {np.mean(length_stats['original']):.1f} 字")
        print(f"  优化后平均长度: {np.mean(length_stats['optimized']):.1f} 字")
        print(f"  平均缩减: {np.mean(length_stats['original']) - np.mean(length_stats['optimized']):.1f} 字")
    else:
        print(f"\n答案长度:")
        print(f"  平均长度: {result_df['optimized_length'].mean():.1f} 字")
    
    print(f"\n长度惩罚分布（根据评分公式）:")
    penalty_1 = (result_df['optimized_length'] <= LENGTH_THRESHOLD_1).sum()
    penalty_09 = ((result_df['optimized_length'] > LENGTH_THRESHOLD_1) & 
                  (result_df['optimized_length'] <= LENGTH_THRESHOLD_2)).sum()
    penalty_075 = (result_df['optimized_length'] > LENGTH_THRESHOLD_2).sum()
    
    print(f"  惩罚系数 1.0  (≤{int(LENGTH_THRESHOLD_1)}字): {penalty_1} 个 ({penalty_1/len(result_df)*100:.1f}%)")
    print(f"  惩罚系数 0.9  ({int(LENGTH_THRESHOLD_1)}-{int(LENGTH_THRESHOLD_2)}字): {penalty_09} 个 ({penalty_09/len(result_df)*100:.1f}%)")
    print(f"  惩罚系数 0.75 (>{int(LENGTH_THRESHOLD_2)}字): {penalty_075} 个 ({penalty_075/len(result_df)*100:.1f}%)")
    
    print(f"\n详细长度分布:")
    print(f"  ≤ 200字: {(result_df['optimized_length'] <= 200).sum()} 个")
    print(f"  201-400字: {((result_df['optimized_length'] > 200) & (result_df['optimized_length'] <= 400)).sum()} 个")
    print(f"  401-600字: {((result_df['optimized_length'] > 400) & (result_df['optimized_length'] <= 600)).sum()} 个")
    print(f"  > 600字: {(result_df['optimized_length'] > 600).sum()} 个")
    
    avg_penalty = result_df['length_penalty'].mean()
    print(f"\n预估平均长度惩罚系数: {avg_penalty:.3f}")
    print(f"{'='*70}")

def preview_results(result_df, n=3):
    """
    预览结果
    """
    print(f"\n{'='*70}")
    print(f"预览前 {n} 个结果:")
    print(f"{'='*70}")
    
    for idx in range(min(n, len(result_df))):
        row = result_df.iloc[idx]
        print(f"\n问题 ID: {row['ques_id']}")
        print(f"问题: {row['question'][:60]}{'...' if len(row['question']) > 60 else ''}")
        print(f"相似度: {row['score']:.4f}")
        if 'original_length' in row:
            print(f"长度: {row['original_length']} → {row['optimized_length']} 字 (惩罚系数: {row['length_penalty']})")
        else:
            print(f"长度: {row['optimized_length']} 字")
        print(f"答案预览: {row['answer'][:150]}{'...' if len(row['answer']) > 150 else ''}")
        print("-" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='批量推理脚本')
    parser.add_argument('--input', type=str, 
                       default='基于运营商文本数据的知识库检索/数据集/a榜数据集/A_question.csv',
                       help='输入问题集文件路径')
    parser.add_argument('--output', type=str, default='submission.csv',
                       help='输出提交文件路径')
    parser.add_argument('--no-optimize', action='store_true',
                       help='不优化答案长度')
    parser.add_argument('--榜', type=str, choices=['a', 'b'], default='a',
                       help='数据集榜次（a或b）')
    
    args = parser.parse_args()
    
    # 自动设置输入输出路径
    if args.榜 == 'a':
        if args.input == parser.get_default('input'):
            args.input = '基于运营商文本数据的知识库检索/数据集/a榜数据集/A_question.csv'
        if args.output == parser.get_default('output'):
            args.output = 'submission_a.csv'
    else:  # b榜
        if args.input == parser.get_default('input'):
            args.input = '基于运营商文本数据的知识库检索/数据集/b榜数据集/B_question.csv'
        if args.output == parser.get_default('output'):
            args.output = 'submission_b.csv'
    
    # 检查输入文件
    if not os.path.exists(args.input):
        print(f"错误: 找不到输入文件 {args.input}")
        exit(1)
    
    # 处理问题
    optimize = not args.no_optimize
    result_df = process_questions_smart(args.input, args.output, optimize_length=optimize)
    
    # 预览结果
    preview_results(result_df, n=3)
    
    print(f"\n提交文件已生成: {args.output}")
    print(f"详细分析文件: {args.output.replace('.csv', '_detail.csv')}")
