#!/usr/bin/env python3
"""
完整对比：所有方法与 PACE-RAG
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

def complete_comparison():
    """完整对比"""
    print("=" * 80)
    print("PACE-RAG vs Our RAG 系统 - 完整对比")
    print("=" * 80)
    
    # 加载所有结果
    results = {
        "Our RAG (基础版)": load_results("results/our_rag_results.json"),
        "Our RAG (改进版)": load_results("results/improved_rag_results.json"),
        "Our RAG (多轮版)": load_results("results/multi_round_rag_results.json"),
    }
    
    # PACE-RAG 论文结果
    pace_rag_results = {
        "PACE-RAG (MIMIC-IV)": {"f1": 0.4722, "precision": None, "recall": None},
        "PACE-RAG (Parkinsons)": {"f1": 0.8084, "precision": None, "recall": None}
    }
    
    # 汇总表格
    print(f"\n性能对比汇总:")
    print(f"{'方法':<25} {'F1':<10} {'Precision':<12} {'Recall':<10} {'合理性':<10}")
    print("-" * 80)
    
    for method_name, result in results.items():
        if result:
            f1 = result.get('macro_f1', 0)
            precision = result.get('macro_precision', 0)
            recall = result.get('macro_recall', 0)
            rationality = result.get('avg_rationality_score', None)
            rationality_str = f"{rationality:.4f}" if rationality else "N/A"
            print(f"{method_name:<25} {f1:<10.4f} {precision:<12.4f} {recall:<10.4f} {rationality_str:<10}")
    
    for method_name, result in pace_rag_results.items():
        f1 = result['f1']
        print(f"{method_name:<25} {f1:<10.4f} {'N/A':<12} {'N/A':<10} {'N/A':<10}")
    
    # 性能趋势分析
    print(f"\n" + "=" * 80)
    print("性能趋势分析")
    print("=" * 80)
    
    basic_f1 = results["Our RAG (基础版)"]['macro_f1'] if results["Our RAG (基础版)"] else 0
    improved_f1 = results["Our RAG (改进版)"]['macro_f1'] if results["Our RAG (改进版)"] else 0
    multi_round_f1 = results["Our RAG (多轮版)"]['macro_f1'] if results["Our RAG (多轮版)"] else 0
    
    print(f"\n1. 版本对比:")
    print(f"   基础版 → 改进版: {improved_f1 - basic_f1:+.4f} ({(improved_f1 - basic_f1)/basic_f1*100:+.1f}%)")
    print(f"   基础版 → 多轮版: {multi_round_f1 - basic_f1:+.4f} ({(multi_round_f1 - basic_f1)/basic_f1*100:+.1f}%)")
    print(f"   改进版 → 多轮版: {multi_round_f1 - improved_f1:+.4f} ({(multi_round_f1 - improved_f1)/improved_f1*100:+.1f}%)")
    
    # 最佳方法
    best_method = max(results.items(), key=lambda x: x[1]['macro_f1'] if x[1] else 0)
    print(f"\n2. 最佳方法: {best_method[0]} (F1 = {best_method[1]['macro_f1']:.4f})")
    
    # 与 PACE-RAG 的差距
    pace_f1 = pace_rag_results["PACE-RAG (MIMIC-IV)"]["f1"]
    print(f"\n3. 与 PACE-RAG 的差距:")
    for method_name, result in results.items():
        if result:
            gap = pace_f1 - result['macro_f1']
            print(f"   {method_name}: {gap:.4f} ({gap/pace_f1*100:.1f}% 差距)")
    
    # 方法特点分析
    print(f"\n" + "=" * 80)
    print("方法特点分析")
    print("=" * 80)
    
    method_features = {
        "Our RAG (基础版)": {
            "检索": "简单哈希嵌入 + 余弦相似度",
            "生成": "基于频率统计",
            "验证": "无",
            "轮次": "单轮",
            "优势": "简单快速",
            "劣势": "缺乏个性化和验证"
        },
        "Our RAG (改进版)": {
            "检索": "改进的医学概念嵌入",
            "生成": "基于频率 + 临床规则",
            "验证": "药物相互作用检查",
            "轮次": "单轮",
            "优势": "有临床规则",
            "劣势": "规则过于简单，可能降低性能"
        },
        "Our RAG (多轮版)": {
            "检索": "医学概念嵌入 + 多轮检索",
            "生成": "多轮生成和细化",
            "验证": "完整的药物相互作用验证器",
            "轮次": "3轮",
            "优势": "类似 PACE-RAG 流程，有验证机制",
            "劣势": "复杂度增加，但性能未显著提升"
        },
        "PACE-RAG": {
            "检索": "FAISS + 预训练语义嵌入",
            "生成": "LLM (Qwen3-8B/Llama-3.1-8B)",
            "验证": "Delta Verifier",
            "轮次": "多轮 (检索 → 生成 → 验证)",
            "优势": "预训练嵌入 + LLM + 验证",
            "劣势": "需要大量计算资源"
        }
    }
    
    for method, features in method_features.items():
        print(f"\n{method}:")
        for key, value in features.items():
            print(f"  {key}: {value}")
    
    # 改进方向
    print(f"\n" + "=" * 80)
    print("关键改进方向（按优先级）")
    print("=" * 80)
    
    improvements = [
        "1. 使用预训练语义嵌入模型 (sentence-transformers/all-MiniLM-L6-v2)",
        "2. 集成开源 LLM (如 Qwen-7B) 进行个性化推荐生成",
        "3. 改进验证机制，实现更精细的药物合理性检查",
        "4. 扩大数据规模，使用真实 MIMIC-IV 数据",
        "5. 优化多轮检索策略，避免重复检索",
        "6. 构建更完整的临床知识库"
    ]
    
    for improvement in improvements:
        print(f"  {improvement}")
    
    # 保存完整报告
    complete_report = {
        "comparison_date": pd.Timestamp.now().isoformat(),
        "results": results,
        "pace_rag_results": pace_rag_results,
        "performance_analysis": {
            "basic_f1": basic_f1,
            "improved_f1": improved_f1,
            "multi_round_f1": multi_round_f1,
            "pace_rag_f1": pace_f1,
            "best_method": best_method[0],
            "best_f1": best_method[1]['macro_f1'] if best_method[1] else 0,
            "gap_to_pace_rag": pace_f1 - (best_method[1]['macro_f1'] if best_method[1] else 0)
        },
        "method_features": method_features,
        "improvement_priorities": improvements
    }
    
    with open("results/complete_comparison_report.json", 'w') as f:
        json.dump(complete_report, f, indent=2, ensure_ascii=False)
    
    print(f"\n完整对比报告已保存到: results/complete_comparison_report.json")
    
    # 最终结论
    print(f"\n" + "=" * 80)
    print("最终结论")
    print("=" * 80)
    print(f"\n1. 我们实现了三种 RAG 方法:")
    print(f"   - 基础版: F1 = {basic_f1:.4f}")
    print(f"   - 改进版: F1 = {improved_f1:.4f}")
    print(f"   - 多轮版: F1 = {multi_round_f1:.4f}")
    print(f"\n2. PACE-RAG 论文报告:")
    print(f"   - MIMIC-IV: F1 = {pace_f1:.4f}")
    print(f"   - Parkinsons: F1 = {pace_rag_results['PACE-RAG (Parkinsons)']['f1']:.4f}")
    print(f"\n3. 性能差距:")
    print(f"   最佳方法 ({best_method[0]}) 与 PACE-RAG (MIMIC-IV) 差距: {pace_f1 - best_method[1]['macro_f1']:.4f} ({(pace_f1 - best_method[1]['macro_f1'])/pace_f1*100:.1f}%)")
    print(f"\n4. 主要发现:")
    print(f"   - 多轮检索和验证机制提高了临床合理性 (0.97)")
    print(f"   - 但简单方法可能在 F1 上表现更好")
    print(f"   - 差距主要来自: 嵌入模型、生成能力、数据规模")
    print(f"\n5. 下一步:")
    print(f"   - 集成预训练嵌入和 LLM")
    print(f"   - 使用真实 MIMIC-IV 数据")
    print(f"   - 优化验证机制")

if __name__ == "__main__":
    complete_comparison()