#!/usr/bin/env python3
"""
对比我们的 RAG 系统与 PACE-RAG
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path

def load_results(file_path):
    """加载结果文件"""
    with open(file_path, 'r') as f:
        return json.load(f)

def compare_methods():
    """对比两种方法"""
    print("=" * 60)
    print("PACE-RAG vs Our RAG 系统对比")
    print("=" * 60)
    
    # 加载我们的结果
    our_results_path = "results/our_rag_results.json"
    if Path(our_results_path).exists():
        our_results = load_results(our_results_path)
        print(f"\n我们的 RAG 系统结果:")
        print(f"  样本数: {our_results['num_samples']}")
        print(f"  宏平均 F1: {our_results['macro_f1']:.4f}")
        print(f"  宏平均 Precision: {our_results['macro_precision']:.4f}")
        print(f"  宏平均 Recall: {our_results['macro_recall']:.4f}")
    else:
        print("未找到我们的结果文件")
        our_results = None
    
    # PACE-RAG 论文报告的结果
    print(f"\nPACE-RAG 论文报告结果:")
    print(f"  MIMIC-IV 基准 (Qwen3-8B): F1 = 0.4722 (47.22%)")
    print(f"  Parkinson's 队列 (Llama-3.1-8B): F1 = 0.8084 (80.84%)")
    
    # 方法对比
    print(f"\n" + "=" * 60)
    print("方法对比分析")
    print("=" * 60)
    
    comparison = {
        "PACE-RAG": {
            "数据": "真实 MIMIC-IV 数据",
            "检索方法": "FAISS + 语义嵌入 (sentence-transformers)",
            "生成模型": "LLM (Qwen3-8B 或 Llama-3.1-8B)",
            "验证机制": "Delta Verifier",
            "评估指标": "Macro F1, Precision, Recall",
            "报告性能": "F1 = 0.4722 (MIMIC-IV)"
        },
        "Our RAG": {
            "数据": "模拟 MIMIC-IV 数据 (100 患者)",
            "检索方法": "简单哈希嵌入 + 余弦相似度",
            "生成模型": "基于频率的推荐 (无 LLM)",
            "验证机制": "无",
            "评估指标": "Macro F1, Precision, Recall",
            "性能": f"F1 = {our_results['macro_f1']:.4f}" if our_results else "N/A"
        }
    }
    
    for method, details in comparison.items():
        print(f"\n{method}:")
        for key, value in details.items():
            print(f"  {key}: {value}")
    
    # 性能差距分析
    if our_results:
        print(f"\n" + "=" * 60)
        print("性能差距分析")
        print("=" * 60)
        
        pace_f1 = 0.4722  # PACE-RAG on MIMIC-IV
        our_f1 = our_results['macro_f1']
        
        gap = pace_f1 - our_f1
        gap_percent = (gap / pace_f1) * 100
        
        print(f"PACE-RAG F1: {pace_f1:.4f}")
        print(f"Our RAG F1: {our_f1:.4f}")
        print(f"差距: {gap:.4f} ({gap_percent:.1f}%)")
        
        # 可能的原因
        print(f"\n可能的原因:")
        reasons = [
            "1. 数据规模差异: PACE-RAG 使用完整 MIMIC-IV (数千患者), 我们只有 100 患者",
            "2. 嵌入模型: PACE-RAG 使用预训练语义嵌入, 我们使用简单哈希嵌入",
            "3. 生成能力: PACE-RAG 使用 LLM 生成个性化推荐, 我们基于频率统计",
            "4. 验证机制: PACE-RAG 有 Delta Verifier 验证, 我们没有验证步骤",
            "5. 临床知识: PACE-RAG 整合临床指南, 我们仅基于统计模式"
        ]
        for reason in reasons:
            print(f"  {reason}")
        
        # 改进建议
        print(f"\n改进建议:")
        suggestions = [
            "1. 使用预训练语义嵌入模型 (如 sentence-transformers)",
            "2. 集成 LLM 进行个性化推荐生成",
            "3. 添加验证机制确保推荐合理性",
            "4. 扩大数据规模并使用真实临床数据",
            "5. 整合临床指南和药物知识库"
        ]
        for suggestion in suggestions:
            print(f"  {suggestion}")
    
    # 保存对比报告
    report = {
        "comparison_date": pd.Timestamp.now().isoformat(),
        "our_results": our_results,
        "pace_rag_results": {
            "mimic_iv_f1": 0.4722,
            "parkinsons_f1": 0.8084,
            "source": "PACE-RAG paper (arXiv:2603.17356)"
        },
        "method_comparison": comparison,
        "performance_gap": {
            "absolute_gap": pace_f1 - our_f1 if our_results else None,
            "relative_gap_percent": ((pace_f1 - our_f1) / pace_f1 * 100) if our_results else None
        }
    }
    
    with open("results/comparison_report.json", 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n对比报告已保存到: results/comparison_report.json")

if __name__ == "__main__":
    compare_methods()