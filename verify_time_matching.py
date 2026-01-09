import pandas as pd
import re
from collections import defaultdict

def extract_years_from_text(text):
    """提取文本中的年份"""
    year_pattern = r'(20[0-9]{2})年?'
    return sorted(set([int(y) for y in re.findall(year_pattern, text)]))

# 读取问题和答案
df = pd.read_csv('submission_a.csv')

print("=" * 80)
print("时间匹配度验证报告")
print("=" * 80)

# 统计分析
time_match_results = {
    'perfect_match': [],  # 完美匹配
    'partial_match': [],  # 部分匹配
    'mismatch': [],       # 不匹配
    'no_time_in_question': [],  # 问题无时间
    'no_time_in_answer': []     # 答案无时间
}

for idx, row in df.iterrows():
    ques_id = row['ques_id']
    question = row['question']
    answer = row['answer']
    
    # 提取时间实体
    question_years = extract_years_from_text(question)
    answer_years = extract_years_from_text(answer)
    
    # 分类
    if not question_years:
        time_match_results['no_time_in_question'].append(ques_id)
    elif not answer_years:
        time_match_results['no_time_in_answer'].append((ques_id, question_years))
    elif set(question_years) == set(answer_years):
        time_match_results['perfect_match'].append((ques_id, question_years))
    elif set(question_years) & set(answer_years):
        time_match_results['partial_match'].append((ques_id, question_years, answer_years))
    else:
        time_match_results['mismatch'].append((ques_id, question_years, answer_years))

# 打印统计
print(f"\n【总体统计】")
print(f"总问题数: {len(df)}")
print(f"包含时间的问题: {len(df) - len(time_match_results['no_time_in_question'])}")
print(f"")
print(f"[OK] 完美匹配: {len(time_match_results['perfect_match'])} 个")
print(f"[WARN] 部分匹配: {len(time_match_results['partial_match'])} 个")
print(f"[ERROR] 完全不匹配: {len(time_match_results['mismatch'])} 个")
print(f"[?] 答案无时间: {len(time_match_results['no_time_in_answer'])} 个")

# 显示不匹配的详细信息
if time_match_results['mismatch']:
    print(f"\n{'=' * 80}")
    print(f"【严重问题】完全不匹配的案例 ({len(time_match_results['mismatch'])}个):")
    print(f"{'=' * 80}")
    
    for ques_id, q_years, a_years in time_match_results['mismatch'][:10]:  # 显示前10个
        row = df[df['ques_id'] == ques_id].iloc[0]
        print(f"\n问题ID: {ques_id}")
        print(f"问题: {row['question']}")
        print(f"  要求年份: {q_years}")
        print(f"  答案年份: {a_years}")
        print(f"  答案预览: {row['answer'][:150]}...")
        print(f"  {'-' * 76}")

# 显示部分匹配
if time_match_results['partial_match']:
    print(f"\n{'=' * 80}")
    print(f"【警告】部分匹配的案例 ({len(time_match_results['partial_match'])}个):")
    print(f"{'=' * 80}")
    
    for ques_id, q_years, a_years in time_match_results['partial_match'][:5]:
        row = df[df['ques_id'] == ques_id].iloc[0]
        print(f"\n问题ID: {ques_id}")
        print(f"  要求年份: {q_years}, 答案年份: {a_years}")
        print(f"  问题: {row['question'][:80]}...")

# 答案缺少时间信息
if time_match_results['no_time_in_answer']:
    print(f"\n{'=' * 80}")
    print(f"【警告】答案缺少时间信息 ({len(time_match_results['no_time_in_answer'])}个):")
    print(f"{'=' * 80}")
    
    for ques_id, q_years in time_match_results['no_time_in_answer'][:5]:
        row = df[df['ques_id'] == ques_id].iloc[0]
        print(f"\n问题ID: {ques_id}")
        print(f"  要求年份: {q_years}")
        print(f"  问题: {row['question']}")
        print(f"  答案预览: {row['answer'][:100]}...")

# 计算准确率
total_time_questions = len(df) - len(time_match_results['no_time_in_question'])
if total_time_questions > 0:
    accuracy = len(time_match_results['perfect_match']) / total_time_questions * 100
    print(f"\n{'=' * 80}")
    print(f"时间匹配准确率: {accuracy:.1f}% ({len(time_match_results['perfect_match'])}/{total_time_questions})")
    print(f"{'=' * 80}")

# 重点检查问题2
print(f"\n{'=' * 80}")
print(f"【重点验证】问题2 - 2022年产业互联网增长")
print(f"{'=' * 80}")
q2 = df[df['ques_id'] == 2].iloc[0]
q2_question_years = extract_years_from_text(q2['question'])
q2_answer_years = extract_years_from_text(q2['answer'])
print(f"问题: {q2['question']}")
print(f"要求年份: {q2_question_years}")
print(f"答案年份: {q2_answer_years}")
print(f"匹配状态: {'✓ 正确' if set(q2_question_years) == set(q2_answer_years) else '✗ 错误'}")
print(f"\n答案内容:")
print(q2['answer'])
print(f"{'=' * 80}")
