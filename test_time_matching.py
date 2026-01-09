import re

# 复制retrival.py中的时间实体提取函数
def extract_time_entities(text):
    """
    从文本中提取时间实体（年份、季度、半年等）
    返回: {"years": [2022, 2023], "quarters": ["Q1", "Q3"], "half_years": ["上半年"]}
    """
    entities = {"years": [], "quarters": [], "half_years": [], "months": []}
    
    # 提取年份（2020-2099）
    year_pattern = r'(20[2-9]\d)年?'
    years = re.findall(year_pattern, text)
    entities["years"] = [int(y) for y in years]
    
    # 提取季度
    quarter_patterns = [
        r'第([一二三四1-4])季度',
        r'([一二三四1-4])季度',
        r'Q([1-4])'
    ]
    for pattern in quarter_patterns:
        quarters = re.findall(pattern, text)
        for q in quarters:
            if q in ['一', '1']:
                entities["quarters"].append('Q1')
            elif q in ['二', '2']:
                entities["quarters"].append('Q2')
            elif q in ['三', '3']:
                entities["quarters"].append('Q3')
            elif q in ['四', '4']:
                entities["quarters"].append('Q4')
    
    # 提取半年
    half_year_patterns = [
        r'上半年',
        r'下半年',
        r'前半年',
        r'后半年'
    ]
    for pattern in half_year_patterns:
        if re.search(pattern, text):
            entities["half_years"].append(pattern)
    
    return entities

def calculate_time_match_score(query_time, doc_time):
    """
    计算时间匹配分数（0-1）
    query_time, doc_time: 由 extract_time_entities 返回的字典
    """
    # 如果查询中没有时间实体，返回中性分数（不影响排序）
    if not any([query_time['years'], query_time['quarters'], query_time['half_years']]):
        return 0.5
    
    # 如果文档中没有时间实体，给低分
    if not any([doc_time['years'], doc_time['quarters'], doc_time['half_years']]):
        return 0.3
    
    score = 0.0
    weight_sum = 0.0
    
    # 年份匹配（最重要，权重1.0）
    if query_time['years']:
        weight_sum += 1.0
        if doc_time['years']:
            # 检查是否有精确年份匹配
            if set(query_time['years']) & set(doc_time['years']):
                score += 1.0
            else:
                # 年份不匹配，给0分（严格）
                score += 0.0
        else:
            # 查询要求特定年份但文档没有，给低分
            score += 0.2
    
    # 季度匹配（次重要，权重0.8）
    if query_time['quarters']:
        weight_sum += 0.8
        if doc_time['quarters']:
            if set(query_time['quarters']) & set(doc_time['quarters']):
                score += 0.8
            else:
                score += 0.3
        else:
            score += 0.4
    
    # 半年匹配（权重0.7）
    if query_time['half_years']:
        weight_sum += 0.7
        if doc_time['half_years']:
            if set(query_time['half_years']) & set(doc_time['half_years']):
                score += 0.7
            else:
                score += 0.3
        else:
            score += 0.4
    
    # 归一化到0-1
    if weight_sum > 0:
        return score / weight_sum
    else:
        return 0.5  # 中性

# 测试
query = "告诉我2022年联通产业互联网收入的同比增长速度。"
doc_2022 = "公司产业互联网继续按下快进键，2022年收入首破700亿大关，同比增长达到29%"
doc_2020 = "2020年首三季度，产业互联网业务收入为人民币326.56亿元，比去年同期上升34.4%"

print("=" * 60)
print(f"查询: {query}")
print("=" * 60)

query_time = extract_time_entities(query)
print(f"\n查询时间实体: {query_time}")

print(f"\n【文档1 - 2022年数据】")
print(f"内容: {doc_2022}")
doc1_time = extract_time_entities(doc_2022)
print(f"时间实体: {doc1_time}")
score1 = calculate_time_match_score(query_time, doc1_time)
print(f"时间匹配分数: {score1:.4f}")

print(f"\n【文档2 - 2020年数据】")
print(f"内容: {doc_2020}")
doc2_time = extract_time_entities(doc_2020)
print(f"时间实体: {doc2_time}")
score2 = calculate_time_match_score(query_time, doc2_time)
print(f"时间匹配分数: {score2:.4f}")

print("\n" + "=" * 60)
print(f"结论: 2022年文档应该得分更高 - {'✓ 正确' if score1 > score2 else '✗ 错误'}")
print("=" * 60)
