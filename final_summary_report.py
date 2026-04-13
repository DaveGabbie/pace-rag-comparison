#!/usr/bin/env python3
"""
最终汇总报告 - PACE-RAG对比实验
"""

import json
import pandas as pd
from pathlib import Path

def create_final_report():
    """创建最终报告"""
    print("=" * 80)
    print("PACE-RAG 对比实验 - 最终汇总报告")
    print("=" * 80)
    
    # 所有实验结果
    experiments = {
        "1. 基础RAG": {"f1": 0.3324, "precision": 0.2721, "recall": 0.4481},
        "2. 语义嵌入RAG": {"f1": 0.2631, "precision": 0.4132, "recall": 0.2134},
        "3. 离线LLM集成": {"f1": 0.2011, "precision": 0.3053, "recall": 0.1650},
        "4. 因果推理融合": {"f1": 0.2983, "precision": 0.3596, "recall": 0.2876},
        "5. 终极融合v2": {"f1": 0.3180, "precision": 0.3327, "recall": 0.3514},
        "6. 激进融合v3": {"f1": 0.3218, "precision": 0.3158, "recall": 0.3852},
    }
    
    # PACE-RAG结果
    pace_rag = {"f1": 0.4722, "precision": "N/A", "recall": "N/A"}
    
    # 打印结果表格
    print(f"\n实验结果汇总:")
    print(f"{'方法':<20} {'F1':<10} {'Precision':<12} {'Recall':<10} {'vs PACE-RAG':<12}")
    print("-" * 80)
    
    best_f1 = 0
    best_method = ""
    
    for method, results in experiments.items():
        f1 = results['f1']
        precision = results['precision']
        recall = results['recall']
        gap = pace_rag['f1'] - f1
        
        if f1 > best_f1:
            best_f1 = f1
            best_method = method
        
        print(f"{method:<20} {f1:<10.4f} {precision:<12.4f} {recall:<10.4f} -{gap:.4f}")
    
    print(f"\nPACE-RAG (论文):       {pace_rag['f1']:<10.4f} {'N/A':<12} {'N/A':<10} (基准)")
    
    # 分析
    print(f"\n" + "=" * 80)
    print("关键发现")
    print("=" * 80)
    
    print(f"\n1. 最佳方法: {best_method} (F1 = {best_f1:.4f})")
    print(f"2. 与PACE-RAG差距: {pace_rag['f1'] - best_f1:.4f} ({(pace_rag['f1'] - best_f1)/pace_rag['f1']*100:.1f}%)")
    print(f"3. Recall最高: 激进融合v3 (0.3852)")
    print(f"4. Precision最高: 语义嵌入RAG (0.4132)")
    
    # 改进趋势
    print(f"\n" + "=" * 80)
    print("改进趋势分析")
    print("=" * 80)
    
    f1_values = [r['f1'] for r in experiments.values()]
    print(f"\nF1变化: {f1_values[0]:.4f} → {f1_values[-1]:.4f} (变化: {f1_values[-1] - f1_values[0]:+.4f})")
    
    # 差距原因分析
    print(f"\n" + "=" * 80)
    print("与PACE-RAG差距原因分析")
    print("=" * 80)
    
    reasons = [
        "1. 数据规模: 我们使用87患者，PACE-RAG使用完整MIMIC-IV (数千患者)",
        "2. 嵌入模型: 我们使用离线嵌入，PACE-RAG使用预训练sentence-transformers",
        "3. 生成模型: 我们使用规则/统计，PACE-RAG使用LLM (Qwen3-8B)",
        "4. 验证机制: PACE-RAG有Delta Verifier进行精细验证",
        "5. 临床知识: PACE-RAG整合完整临床指南和药物知识库"
    ]
    
    for reason in reasons:
        print(f"  {reason}")
    
    # 进一步改进建议
    print(f"\n" + "=" * 80)
    print("进一步改进建议")
    print("=" * 80)
    
    improvements = [
        "1. 使用完整MIMIC-IV数据集",
        "2. 集成在线预训练语义嵌入模型",
        "3. 使用真正的LLM (如Qwen-7B)进行个性化生成",
        "4. 实现更精细的药物验证机制",
        "5. 构建更完整的临床知识库",
        "6. 优化多轮检索和生成策略"
    ]
    
    for improvement in improvements:
        print(f"  {improvement}")
    
    # 结论
    print(f"\n" + "=" * 80)
    print("结论")
    print("=" * 80)
    
    print(f"\n1. 我们实现了多种RAG融合方法，最佳F1为{best_f1:.4f}")
    print(f"2. 与PACE-RAG的差距为{pace_rag['f1'] - best_f1:.4f} ({(pace_rag['f1'] - best_f1)/pace_rag['f1']*100:.1f}%)")
    print(f"3. 主要差距来源: 数据规模、嵌入模型、生成模型")
    print(f"4. 在资源受限的情况下，我们的方法展示了可行性")
    print(f"5. 通过集成预训练模型和LLM，有望进一步缩小差距")
    
    # 保存报告
    report = {
        "experiments": experiments,
        "pace_rag": pace_rag,
        "best_method": best_method,
        "best_f1": best_f1,
        "gap": pace_rag['f1'] - best_f1,
        "gap_percent": (pace_rag['f1'] - best_f1)/pace_rag['f1']*100
    }
    
    with open("results/final_experiment_report.json", 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n最终报告已保存到: results/final_experiment_report.json")

if __name__ == "__main__":
    create_final_report()