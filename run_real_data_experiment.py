#!/usr/bin/env python3
"""
在真实 MIMIC-IV 数据上运行实验
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入我们的 RAG 系统
from our_rag_drug_recommendation import RAGDrugRecommender, DrugRecommendationConfig
from multi_round_rag import MultiRoundRAGDrugRecommender, MultiRoundRAGConfig

def load_real_data(data_dir="real_data_sample"):
    """加载真实数据"""
    data_dir = Path(data_dir)
    
    # 加载训练数据
    train_file = data_dir / "mimic_train.csv"
    test_file = data_dir / "mimic_test.csv"
    
    if not train_file.exists() or not test_file.exists():
        print(f"错误: 数据文件不存在")
        return None, None
    
    train_data = pd.read_csv(train_file)
    test_data = pd.read_csv(test_file)
    
    print(f"加载真实数据:")
    print(f"  训练集: {len(train_data)} 条记录")
    print(f"  测试集: {len(test_data)} 条记录")
    
    return train_data, test_data

def run_basic_rag(train_data, test_data, output_file="results/real_basic_rag_results.json"):
    """运行基础 RAG 系统"""
    print("\n" + "="*60)
    print("运行基础 RAG 系统")
    print("="*60)
    
    # 创建配置
    config = DrugRecommendationConfig(
        retrieval_top_k=7,
        similarity_threshold=0.3,  # 降低阈值以适应真实数据
        random_seed=42
    )
    
    # 创建推荐系统
    recommender = RAGDrugRecommender(config)
    
    # 构建索引
    recommender.build_index(train_data)
    
    # 评估
    results = recommender.evaluate(test_data)
    
    # 保存结果
    Path(output_file).parent.mkdir(exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n基础 RAG 结果:")
    print(f"  样本数: {results['num_samples']}")
    print(f"  宏平均 F1: {results['macro_f1']:.4f}")
    print(f"  宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"  宏平均 Recall: {results['macro_recall']:.4f}")
    
    return results

def run_multi_round_rag(train_data, test_data, output_file="results/real_multi_round_rag_results.json"):
    """运行多轮 RAG 系统"""
    print("\n" + "="*60)
    print("运行多轮 RAG 系统")
    print("="*60)
    
    # 创建配置
    config = MultiRoundRAGConfig(
        num_rounds=3,
        retrieval_top_k=7,
        similarity_threshold=0.3,
        enable_verifier=True,
        random_seed=42
    )
    
    # 创建推荐系统
    recommender = MultiRoundRAGDrugRecommender(config)
    
    # 构建索引
    recommender.build_index(train_data)
    
    # 评估
    results = recommender.evaluate(test_data)
    
    # 保存结果
    Path(output_file).parent.mkdir(exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n多轮 RAG 结果:")
    print(f"  样本数: {results['num_samples']}")
    print(f"  宏平均 F1: {results['macro_f1']:.4f}")
    print(f"  宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"  宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"  平均合理性分数: {results.get('avg_rationality_score', 'N/A')}")
    
    return results

def compare_with_pace_rag(our_results):
    """与 PACE-RAG 对比"""
    print("\n" + "="*60)
    print("与 PACE-RAG 对比")
    print("="*60)
    
    # PACE-RAG 论文结果
    pace_rag_results = {
        "PACE-RAG (MIMIC-IV)": {"f1": 0.4722},
        "PACE-RAG (Parkinsons)": {"f1": 0.8084}
    }
    
    print(f"\n性能对比:")
    print(f"{'方法':<30} {'F1':<10}")
    print("-" * 40)
    
    for method, result in our_results.items():
        if result:
            print(f"{method:<30} {result['macro_f1']:<10.4f}")
    
    for method, result in pace_rag_results.items():
        print(f"{method:<30} {result['f1']:<10.4f}")
    
    # 计算差距
    print(f"\n性能差距分析:")
    for method, result in our_results.items():
        if result:
            gap = pace_rag_results["PACE-RAG (MIMIC-IV)"]["f1"] - result['macro_f1']
            print(f"{method} vs PACE-RAG (MIMIC-IV): {gap:.4f} ({gap/pace_rag_results['PACE-RAG (MIMIC-IV)']['f1']*100:.1f}% 差距)")
    
    return pace_rag_results

def analyze_results(our_results, pace_rag_results):
    """分析结果"""
    print("\n" + "="*60)
    print("结果分析")
    print("="*60)
    
    # 找到最佳方法
    best_method = None
    best_f1 = 0
    
    for method, result in our_results.items():
        if result and result['macro_f1'] > best_f1:
            best_f1 = result['macro_f1']
            best_method = method
    
    print(f"\n最佳方法: {best_method} (F1 = {best_f1:.4f})")
    
    # 分析原因
    print(f"\n与 PACE-RAG 的差距原因:")
    reasons = [
        "1. 数据规模: 我们只有 87 患者，PACE-RAG 使用完整 MIMIC-IV",
        "2. 嵌入模型: 我们用简单嵌入，PACE-RAG 用预训练语义嵌入",
        "3. 生成能力: 我们基于统计，PACE-RAG 用 LLM 生成",
        "4. 验证机制: 我们验证简单，PACE-RAG 有 Delta Verifier",
        "5. 临床知识: 我们知识有限，PACE-RAG 整合完整临床指南"
    ]
    
    for reason in reasons:
        print(f"  {reason}")
    
    # 改进建议
    print(f"\n改进建议:")
    suggestions = [
        "1. 使用预训练语义嵌入模型",
        "2. 集成开源 LLM 进行个性化推荐",
        "3. 扩大数据规模",
        "4. 改进验证机制",
        "5. 构建更完整的临床知识库"
    ]
    
    for suggestion in suggestions:
        print(f"  {suggestion}")

def main():
    """主函数"""
    print("="*60)
    print("真实 MIMIC-IV 数据实验")
    print("="*60)
    
    # 1. 加载真实数据
    train_data, test_data = load_real_data("real_data_sample")
    if train_data is None:
        return
    
    # 2. 运行基础 RAG
    basic_results = run_basic_rag(train_data, test_data)
    
    # 3. 运行多轮 RAG
    multi_round_results = run_multi_round_rag(train_data, test_data)
    
    # 4. 汇总结果
    our_results = {
        "Our RAG (基础版)": basic_results,
        "Our RAG (多轮版)": multi_round_results
    }
    
    # 5. 与 PACE-RAG 对比
    pace_rag_results = compare_with_pace_rag(our_results)
    
    # 6. 分析结果
    analyze_results(our_results, pace_rag_results)
    
    # 7. 保存完整报告
    complete_report = {
        "experiment_date": pd.Timestamp.now().isoformat(),
        "data_info": {
            "source": "真实 MIMIC-IV 数据",
            "patients": 87,
            "admissions": 187,
            "train_size": len(train_data),
            "test_size": len(test_data),
            "unique_drugs": 524,
            "unique_diagnoses": 1104
        },
        "our_results": our_results,
        "pace_rag_results": pace_rag_results,
        "best_method": "Our RAG (多轮版)" if multi_round_results and basic_results and 
                      multi_round_results['macro_f1'] > basic_results['macro_f1'] 
                      else "Our RAG (基础版)",
        "conclusion": "在真实 MIMIC-IV 数据上，我们的 RAG 系统实现了基础性能，但与 PACE-RAG 的差距主要来自嵌入模型、生成能力和数据规模的差异。"
    }
    
    with open("results/real_data_experiment_report.json", 'w') as f:
        json.dump(complete_report, f, indent=2, ensure_ascii=False)
    
    print(f"\n完整实验报告已保存到: results/real_data_experiment_report.json")
    
    # 总结
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print(f"\n1. 数据规模: 真实 MIMIC-IV 数据，87 患者，187 住院记录")
    print(f"2. 实验结果:")
    if basic_results:
        print(f"   - 基础 RAG: F1 = {basic_results['macro_f1']:.4f}")
    if multi_round_results:
        print(f"   - 多轮 RAG: F1 = {multi_round_results['macro_f1']:.4f}")
    print(f"   - PACE-RAG (论文): F1 = {pace_rag_results['PACE-RAG (MIMIC-IV)']['f1']:.4f}")
    print(f"\n3. 结论: 在真实数据上验证了方法的可行性，但性能仍有差距")
    print(f"4. 下一步: 集成预训练嵌入和 LLM 以缩小差距")

if __name__ == "__main__":
    main()