import json

print("搜索向量库中的'产业互联网'+'29%'数据...")
print("=" * 70)

found_count = 0
with open('vector_db/chunks.json', 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        text = data['text']
        
        # 检查是否包含"产业互联网"和"29"
        if '产业互联网' in text and '29' in text:
            found_count += 1
            meta = data['metadata']
            print(f"\n[找到 #{found_count}]")
            print(f"来源: {meta.get('source', 'N/A')} 第{meta.get('page', 'N/A')}页")
            print(f"内容预览: {text[:250]}...")
            print("-" * 70)
            
            if found_count >= 5:  # 只显示前5个
                break

if found_count == 0:
    print("\n未找到包含'产业互联网'和'29'的数据块")
else:
    print(f"\n共找到 {found_count} 个相关数据块（仅显示前5个）")
