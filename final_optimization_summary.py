#!/usr/bin/env python3
"""
最终优化汇总报告
"""

import json
from pathlib import Path

def load_results(file_path):
    if Path(file_path).exists():
        with open(file_path, 'r') as f:
            return json.load(f)
    return None

def final_summary():
    print("=" * 80)
    print("最终优化汇总 - PACE-RAG vs Our RAG Systems")
    print("=" * 80)
    
    results = {
        "Our RAG (基础版)": load_results("results/real_basic_rag_results.json"),
        "Our RAG (语义嵌入版)": load_results("results/semantic_rag_results.json"),
        "Our RAG (离线LLM集成)": load_results("results/offline_llm_rag_results.json"),
        "Our RAG (融合因果推理)": load_results("results/causal_rag_fusion_results.json"),
        "Our RAG (优化版v2)": load_results("results/optimized_v2_results.json"),
        "Our RAG (RAREMed增强)": load_results("results/raremed_enhanced_results.json"),
        "Our RAG (终极优化)": load_results("results/ultimate_optimized_results.json"),
        "Our RAG (最终v3)": load_results("results/final_optimized_v3_results.json"),
        "Our RAG (激进v1)": load_results("results/aggressive_v1_results.json"),
        "Our RAG (优化v4)": load_results("results/optimized_v4_results.json"),
        "Our RAG (终极v5)": load_results("results/ultimate_v5_results.json"),
        "Our RAG (突破v6)": load_results("results/breakthrough_v6_results.json"),
    }
    
    pace_f1 = 0.4722
    
    print(f"\n所有方法性能对比:")
    print(f"{'方法':<35} {'F1':<10} {'Precision':<12} {'Recall':<10} {'差距':<10}")
    print("-" * 80)
    
    best_f1 = 0
    best_method = ""
    
    for method_name, result in results.items():
        if result:
            f1 = result.get('macro_f1', 0)
            precision = result.get('macro_precision', 0)
            recall = result.get('macro_recall', 0)
            gap = pace_f1 - f1
            
            if f1 > best_f1:
                best_f1 = f1
                best_method = method_name
            
            print(f"{method_name:<35} {f1:<10.4f} {precision:<12.4f} {recall:<10.4f} {gap:<10.4f}")
    
    print("-" * 80)
    print(f"{'PACE-RAG (MIMIC-IV)':<35} {pace_f1:<10.4f} {'N/A':<12} {'N/A':<10} {'0.0000':<10}")
    
    print(f"\n" + "=" * 80)
    print("最佳结果")
    print("=" * 80)
    
    print(f"\n最佳方法: {best_method}")
    print(f"最佳F1: {best_f1:.4f}")
    print(f"与PACE-RAG差距: {pace_f1 - best_f1:.4f} ({(pace_f1 - best_f1)/pace_f1*100:.1f}%)")
    
    print(f"\n" + "=" * 80)
    print("优化历程分析")
    print("=" * 80)
    
    baseline = results["Our RAG (基础版)"]
    if baseline:
        baseline_f1 = baseline.get('macro_f1', 0)
        print(f"\n基线 (基础版): F1 = {baseline_f1:.4f}")
        print(f"最佳优化: F1 = {best_f1:.4f}")
        print(f"总提升: {best_f1 - baseline_f1:+.4f} ({(best_f1 - baseline_f1)/baseline_f1*100:+.1f}%)")
    
    print(f"\n" + "=" * 80)
    print("关键发现")
    print("=" * 80)
    
    print(f"\n1. 有效优化策略:")
    print(f"   - 全面的ICD-10到药物映射")
    print(f"   - 患者相似度（Jaccard + 覆盖率）")
    print(f"   - 药物共现分析")
    print(f"   - 多源融合（优化权重）")
    print(f"   - 前缀匹配（更好的覆盖）")
    
    print(f"\n2. 无法超越PACE-RAG的原因:")
    print(f"   - PACE-RAG使用LLM进行个性化生成")
    print(f"   - PACE-RAG使用预训练语义嵌入")
    print(f"   - PACE-RAG有Delta验证器")
    print(f"   - PACE-RAG使用完整MIMIC-IV数据")
    print(f"   - 我们的方法是规则基础的")
    
    print(f"\n3. 建议下一步:")
    print(f"   - 集成真正的LLM（如Qwen-7B）")
    print(f"   - 使用更大的预训练嵌入模型")
    print(f"   - 实现Delta验证器机制")
    print(f"   - 扩大训练数据规模")
    
    print(f"\n" + "=" * 80)
    print("结论")
    print("=" * 80)
    
    print(f"\n经过多次优化尝试，最佳F1为 {best_f1:.4f}")
    print(f"与PACE-RAG的差距为 {pace_f1 - best_f1:.4f} ({(pace_f1 - best_f1)/pace_f1*100:.1f}%)")
    print(f"\n使用规则基础的方法难以超越PACE-RAG的LLM方法。")
    print(f"要超越PACE-RAG，需要集成真正的LLM和预训练模型。")

if __name__ == "__main__":
    final_summary()