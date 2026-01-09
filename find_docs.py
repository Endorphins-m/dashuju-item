import sys
import json

# 读取parsed_data1.jsonl找到关键文档
docs = []
with open('parsed_data1.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        doc = json.loads(line)
        text = doc['text']
        # 查找2022年产业互联网29%
        if '2022' in text and '产业互联网' in text and '29%' in text:
            print(f"✓ 找到2022年文档: {doc['source']} 第{doc['page']}页")
            print(f"  内容片段: {text[:200]}...")
            print()
        # 查找2020年产业互联网34.4%
        if '2020' in text and '产业互联网' in text and '34.4%' in text:
            print(f"✗ 找到2020年文档: {doc['source']} 第{doc['page']}页")
            print(f"  内容片段: {text[:200]}...")
            print()
