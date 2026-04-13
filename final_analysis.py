#!/usr/bin/env python3
"""
最终分析：对比所有方法
"""

import json
import pandas as pd
from pathlib import Path

def load_results(file_path):
    """加载结果文件"""
    if Path(file_path).exists():
        with open(file_path, 'r') as f:
            return json.load(f)
    return None

def final_analysis():
    """最终分析"""
    print("=" * 70)
    print("PACE-RAG vs Our RAG 系统 - 最终分析")
    print("=" * 70)
    
    # 加载所有结果
    basic_results = load_results("results/our_rag_results.json")
    improved_results = load_results("results/improved_rag_results.json")
    
    # PACE-RAG 论文结果
    pace_rag_results = {
        "mimic_iv": {"f1": 0.4722, "precision": None, "recall": None},
        "parkinsons": {"f1": 0.8084, "precision": None, "recall": None}
    }
    
    # 汇总结果
    print(f"\n性能对比汇总:")
    print(f"{'方法':<30} {'F1':<10} {'Precision':<12} {'Recall':<10}")
    print("-" * 70)
    
    if basic_results:
        print(f"{'Our RAG (基础版)':<30} {basic_results['macro_f1']:<10.4f} {basic_results['macro_precision']:<12.4f} {basic_results['macro_recall']:<10.4f}")
    
    if improved_results:
        print(f"{'Our RAG (改进版)':<30} {improved_results['macro_f1']:<10.4f} {improved_results['macro_precision']:<12.4f} {improved_results['macro_recall']:<10.4f}")
    
    print(f"{'PACE-RAG (MIMIC-IV)':<30} {pace_rag_results['mimic_iv']['f1']:<10.4f} {'N/A':<12} {'N/A':<10}")
    print(f"{'PACE-RAG (Parkinsons)':<30} {pace_rag_results['parkinsons']['f1']:<10.4f} {'N/A':<12} {'N/A':<10}")
    
    # 分析
    print(f"\n" + "=" * 70)
    print("关键发现")
    print("=" * 70)
    
    if basic_results and improved_results:
        print(f"\n1. 改进效果:")
        print(f"   基础版 F1: {basic_results['macro_f1']:.4f}")
        print(f"   改进版 F1: {improved_results['macro_f1']:.4f}")
        improvement = improved_results['macro_f1'] - basic_results['macro_f1']
        print(f"   变化: {improvement:+.4f} ({improvement/basic_results['macro_f1']*100:+.1f}%)")
        
        if improvement < 0:
            print(f"   注意: 改进版性能下降，可能原因:")
            print(f"     - 临床规则过于激进，添加了不必要药物")
            print(f"     - 药物相互作用检查过于保守")
            print(f"     - 需要更精细的规则调整")
    
    print(f"\n2. 与 PACE-RAG 的差距:")
    if basic_results:
        gap = pace_rag_results['mimic_iv']['f1'] - basic_results['macro_f1']
        print(f"   基础版 vs PACE-RAG (MIMIC-IV): {gap:.4f} ({gap/pace_rag_results['mimic_iv']['f1']*100:.1f}% 差距)")
    
    print(f"\n3. 主要限制因素:")
    limitations = [
        "数据规模: 我们只有 100 患者，PACE-RAG 使用完整 MIMIC-IV (数千患者)",
        "嵌入模型: 我们使用简单哈希嵌入，PACE-RAG 使用预训练语义嵌入",
        "生成能力: 我们基于统计规则，PACE-RAG 使用 LLM 生成个性化推荐",
        "验证机制: 我们没有验证，PACE-RAG 有 Delta Verifier",
        "临床知识: 我们只有简单规则，PACE-RAG 整合完整临床指南"
    ]
    for i, limitation in enumerate(limitations, 1):
        print(f"   {i}. {limitation}")
    
    print(f"\n4. 潜在改进方向:")
    improvements = [
        "使用预训练语义嵌入模型 (sentence-transformers)",
        "集成开源 LLM (如 Qwen-7B) 进行推荐生成",
        "实现简单的验证机制检查推荐合理性",
        "扩大数据规模，使用真实 MIMIC-IV 数据",
        "构建更完整的临床知识库和药物相互作用数据库",
        "实现多轮检索和生成，类似 PACE-RAG 的 RAG 流程"
    ]
    for i, improvement in enumerate(improvements, 1):
        print(f"   {i}. {improvement}")
    
    # 保存最终报告
    final_report = {
        "analysis_date": pd.Timestamp.now().isoformat(),
        "results": {
            "our_rag_basic": basic_results,
            "our_rag_improved": improved_results,
            "pace_rag_paper": pace_rag_results
        },
        "key_findings": {
            "best_our_f1": basic_results['macro_f1'] if basic_results else None,
            "pace_rag_f1": pace_rag_results['mimic_iv']['f1'],
            "performance_gap": pace_rag_results['mimic_iv']['f1'] - basic_results['macro_f1'] if basic_results else None,
            "limitations": limitations,
            "improvement_directions": improvements
        },
        "conclusion": "我们的简单 RAG 系统在模拟数据上实现了基础性能，但与 PACE-RAG 的性能差距主要来自数据规模、嵌入模型、生成能力和临床知识的差异。通过集成预训练嵌入、LLM 生成和验证机制，有望显著缩小差距。"
    }
    
    with open("results/final_analysis_report.json", 'w') as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)
    
    print(f"\n最终分析报告已保存到: results/final_analysis_report.json")
    
    # 总结
    print(f"\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print(f"\n实验目标: 用我们的 RAG 方法做 PACE-RAG 同样实验，对比效果")
    print(f"实验结果:")
    if basic_results:
        print(f"  - 我们的 RAG 系统 (基础版): F1 = {basic_results['macro_f1']:.4f}")
    if improved_results:
        print(f"  - 我们的 RAG 系统 (改进版): F1 = {improved_results['macro_f1']:.4f}")
    print(f"  - PACE-RAG (论文报告): F1 = {pace_rag_results['mimic_iv']['f1']:.4f}")
    print(f"\n结论: 在当前实现下，我们的方法性能低于 PACE-RAG，但通过分析差距原因")
    print(f"      和改进方向，为进一步优化提供了清晰路线图。")

if __name__ == "__main__":
    final_analysis()