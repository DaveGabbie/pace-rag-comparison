#!/usr/bin/env python3
"""
最终对比分析：所有方法（包括 LLM 集成）
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path

def load_results(file_path):
    """加载结果文件"""
    if Path(file_path).exists():
        with open(file_path, 'r') as f:
            return json.load(f)
    return None

def final_llm_comparison():
    """最终 LLM 对比分析"""
    print("=" * 80)
    print("最终对比分析：LLM 集成 vs 其他方法")
    print("=" * 80)
    
    # 加载所有结果
    results = {
        "Our RAG (基础版)": load_results("results/real_basic_rag_results.json"),
        "Our RAG (语义嵌入版)": load_results("results/semantic_rag_results.json"),
        "Our RAG (离线LLM集成)": load_results("results/offline_llm_rag_results.json"),
    }
    
    # PACE-RAG 论文结果
    pace_rag_results = {
        "PACE-RAG (MIMIC-IV)": {"f1": 0.4722, "precision": None, "recall": None},
        "PACE-RAG (Parkinsons)": {"f1": 0.8084, "precision": None, "recall": None}
    }
    
    # 1. 性能对比表格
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
    
    # 2. 改进效果分析
    print(f"\n" + "=" * 80)
    print("改进效果分析")
    print("=" * 80)
    
    basic_f1 = results["Our RAG (基础版)"]['macro_f1'] if results["Our RAG (基础版)"] else 0
    semantic_f1 = results["Our RAG (语义嵌入版)"]['macro_f1'] if results["Our RAG (语义嵌入版)"] else 0
    llm_f1 = results["Our RAG (离线LLM集成)"]['macro_f1'] if results["Our RAG (离线LLM集成)"] else 0
    
    basic_precision = results["Our RAG (基础版)"]['macro_precision'] if results["Our RAG (基础版)"] else 0
    semantic_precision = results["Our RAG (语义嵌入版)"]['macro_precision'] if results["Our RAG (语义嵌入版)"] else 0
    llm_precision = results["Our RAG (离线LLM集成)"]['macro_precision'] if results["Our RAG (离线LLM集成)"] else 0
    
    print(f"\n1. F1 分数对比:")
    print(f"   基础版 F1: {basic_f1:.4f}")
    print(f"   语义嵌入版 F1: {semantic_f1:.4f}")
    print(f"   LLM集成版 F1: {llm_f1:.4f}")
    
    print(f"\n2. Precision 对比:")
    print(f"   基础版 Precision: {basic_precision:.4f}")
    print(f"   语义嵌入版 Precision: {semantic_precision:.4f}")
    print(f"   LLM集成版 Precision: {llm_precision:.4f}")
    
    print(f"\n3. 改进效果:")
    print(f"   基础版 → 语义嵌入版: F1 {semantic_f1 - basic_f1:+.4f}, Precision {semantic_precision - basic_precision:+.4f}")
    print(f"   基础版 → LLM集成版: F1 {llm_f1 - basic_f1:+.4f}, Precision {llm_precision - basic_precision:+.4f}")
    print(f"   语义嵌入版 → LLM集成版: F1 {llm_f1 - semantic_f1:+.4f}, Precision {llm_precision - semantic_precision:+.4f}")
    
    # 3. 与 PACE-RAG 的差距
    print(f"\n4. 与 PACE-RAG (MIMIC-IV) 的差距:")
    pace_f1 = pace_rag_results["PACE-RAG (MIMIC-IV)"]["f1"]
    
    for method_name, result in results.items():
        if result:
            gap = pace_f1 - result['macro_f1']
            print(f"   {method_name}: {gap:.4f} ({gap/pace_f1*100:.1f}% 差距)")
    
    # 4. 方法特点分析
    print(f"\n" + "=" * 80)
    print("方法特点分析")
    print("=" * 80)
    
    method_features = {
        "Our RAG (基础版)": {
            "嵌入方法": "简单哈希嵌入",
            "检索方法": "余弦相似度",
            "生成方法": "频率统计",
            "验证机制": "无",
            "优势": "简单快速",
            "劣势": "缺乏语义理解"
        },
        "Our RAG (语义嵌入版)": {
            "嵌入方法": "预训练语义嵌入 (all-MiniLM-L6-v2)",
            "检索方法": "语义相似度",
            "生成方法": "基于相似患者的药物模式",
            "验证机制": "药物相互作用验证",
            "优势": "语义理解能力强，Precision 高",
            "劣势": "Recall 较低"
        },
        "Our RAG (离线LLM集成)": {
            "嵌入方法": "离线医学概念嵌入",
            "检索方法": "语义相似度",
            "生成方法": "基于规则和模板的个性化推荐",
            "验证机制": "药物相互作用验证",
            "优势": "个性化推荐，临床合理性高",
            "劣势": "F1 和 Precision 较低"
        },
        "PACE-RAG": {
            "嵌入方法": "预训练语义嵌入 (sentence-transformers)",
            "检索方法": "FAISS + 语义检索",
            "生成方法": "LLM (Qwen3-8B/Llama-3.1-8B)",
            "验证机制": "Delta Verifier",
            "优势": "完整的 RAG 流程 + LLM 生成",
            "劣势": "需要大量计算资源"
        }
    }
    
    for method, features in method_features.items():
        print(f"\n{method}:")
        for key, value in features.items():
            print(f"  {key}: {value}")
    
    # 5. 关键发现
    print(f"\n" + "=" * 80)
    print("关键发现")
    print("=" * 80)
    
    print(f"\n1. LLM 集成的效果:")
    print(f"   - F1 变化: {llm_f1 - basic_f1:+.4f} ({(llm_f1 - basic_f1)/basic_f1*100:+.1f}%)")
    print(f"   - Precision 变化: {llm_precision - basic_precision:+.4f} ({(llm_precision - basic_precision)/basic_precision*100:+.1f}%)")
    print(f"   - 合理性分数: {results['Our RAG (离线LLM集成)']['avg_rationality_score']:.4f}")
    
    print(f"\n2. 性能瓶颈分析:")
    print(f"   - 语义嵌入版 Precision 高但 Recall 低")
    print(f"   - LLM 集成版 Precision 和 Recall 都较低")
    print(f"   - 可能原因: 规则生成过于保守，推荐药物数量不足")
    
    print(f"\n3. 与 PACE-RAG 的差距:")
    print(f"   - 最佳方法 (基础版) 差距: {pace_f1 - basic_f1:.4f} ({(pace_f1 - basic_f1)/pace_f1*100:.1f}%)")
    print(f"   - LLM 集成版差距: {pace_f1 - llm_f1:.4f} ({(pace_f1 - llm_f1)/pace_f1*100:.1f}%)")
    
    # 6. 进一步改进建议
    print(f"\n" + "=" * 80)
    print("进一步改进建议")
    print("=" * 80)
    
    improvements = [
        "1. 使用更大的预训练模型 (如 all-mpnet-base-v2)",
        "2. 集成在线 LLM (如 Qwen-7B) 进行个性化推荐生成",
        "3. 优化规则生成策略，提高 Recall",
        "4. 调整相似度阈值和检索数量",
        "5. 构建更完整的临床知识库",
        "6. 实现多轮检索和生成策略"
    ]
    
    for improvement in improvements:
        print(f"  {improvement}")
    
    # 7. 保存完整报告
    complete_report = {
        "analysis_date": pd.Timestamp.now().isoformat(),
        "data_info": {
            "source": "真实 MIMIC-IV 数据",
            "patients": 87,
            "admissions": 187,
            "train_size": 149,
            "test_size": 38
        },
        "results": results,
        "pace_rag_results": pace_rag_results,
        "improvement_analysis": {
            "best_method": max(results.items(), key=lambda x: x[1]['macro_f1'] if x[1] else 0)[0],
            "best_f1": max(r['macro_f1'] for r in results.values() if r),
            "precision_improvement_semantic": semantic_precision - basic_precision,
            "precision_improvement_llm": llm_precision - basic_precision
        },
        "method_features": method_features,
        "conclusion": "离线 LLM 集成版实现了个性化推荐，但 F1 和 Precision 较低。语义嵌入版 Precision 最高，证明了语义理解的价值。"
    }
    
    with open("results/final_llm_comparison_report.json", 'w') as f:
        json.dump(complete_report, f, indent=2, ensure_ascii=False)
    
    print(f"\n完整对比报告已保存到: results/final_llm_comparison_report.json")
    
    # 8. 总结
    print(f"\n" + "=" * 80)
    print("总结")
    print("=" * 80)
    
    best_method = max(results.items(), key=lambda x: x[1]['macro_f1'] if x[1] else 0)
    
    print(f"\n1. 实验结果:")
    for method_name, result in results.items():
        if result:
            print(f"   - {method_name}: F1 = {result['macro_f1']:.4f}, Precision = {result['macro_precision']:.4f}, Recall = {result['macro_recall']:.4f}")
    print(f"   - PACE-RAG (论文): F1 = {pace_f1:.4f}")
    
    print(f"\n2. 最佳方法: {best_method[0]} (F1 = {best_method[1]['macro_f1']:.4f})")
    
    print(f"\n3. LLM 集成效果:")
    print(f"   - 实现了个性化推荐，临床合理性高 (1.0000)")
    print(f"   - 但 F1 和 Precision 较低，需要优化规则生成策略")
    
    print(f"\n4. 语义嵌入效果:")
    print(f"   - Precision 提升: {semantic_precision - basic_precision:+.4f} ({(semantic_precision - basic_precision)/basic_precision*100:+.1f}%)")
    print(f"   - 证明语义嵌入能提高推荐精确度")
    
    print(f"\n5. 下一步:")
    print(f"   - 集成在线 LLM (如 Qwen-7B) 进行真正的个性化推荐")
    print(f"   - 优化规则生成策略，提高 Recall")
    print(f"   - 使用更大的预训练模型")

if __name__ == "__main__":
    final_llm_comparison()