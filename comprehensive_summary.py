#!/usr/bin/env python3
"""
综合汇总报告
"""

import json
from pathlib import Path

def load_results(file_path):
    if Path(file_path).exists():
        with open(file_path, 'r') as f:
            return json.load(f)
    return None

def comprehensive_summary():
    print("=" * 80)
    print("PACE-RAG vs Our RAG Systems - Comprehensive Summary")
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
    }
    
    pace_f1 = 0.4722  # PACE-RAG MIMIC-IV
    
    print(f"\nPerformance Comparison:")
    print(f"{'Method':<30} {'F1':<10} {'Precision':<12} {'Recall':<10} {'Gap to PACE':<15}")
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
            
            print(f"{method_name:<30} {f1:<10.4f} {precision:<12.4f} {recall:<10.4f} {gap:<15.4f}")
    
    print("-" * 80)
    print(f"{'PACE-RAG (MIMIC-IV)':<30} {pace_f1:<10.4f} {'N/A':<12} {'N/A':<10} {'0.0000':<15}")
    
    print(f"\n" + "=" * 80)
    print("Key Findings")
    print("=" * 80)
    
    print(f"\n1. Best Method: {best_method}")
    print(f"   - F1: {best_f1:.4f}")
    print(f"   - Gap to PACE-RAG: {pace_f1 - best_f1:.4f} ({(pace_f1 - best_f1)/pace_f1*100:.1f}%)")
    
    print(f"\n2. Improvement Journey:")
    if results["Our RAG (基础版)"]:
        basic_f1 = results["Our RAG (基础版)"].get('macro_f1', 0)
        print(f"   - Baseline (Basic): {basic_f1:.4f}")
        
        if results["Our RAG (最终v3)"]:
            final_f1 = results["Our RAG (最终v3)"].get('macro_f1', 0)
            print(f"   - Final Optimized: {final_f1:.4f}")
            print(f"   - Improvement: {final_f1 - basic_f1:+.4f} ({(final_f1 - basic_f1)/basic_f1*100:+.1f}%)")
    
    print(f"\n3. Key Techniques That Worked:")
    techniques = [
        "1. Comprehensive ICD-10 to drug mapping",
        "2. Patient similarity with Jaccard + coverage scoring",
        "3. Drug co-occurrence analysis",
        "4. Multi-source fusion with optimized weights",
        "5. Prefix matching for better coverage"
    ]
    for tech in techniques:
        print(f"   {tech}")
    
    print(f"\n4. Remaining Gap Analysis:")
    print(f"   - Gap: {pace_f1 - best_f1:.4f}")
    print(f"   - Possible reasons:")
    print(f"     * PACE-RAG uses LLM for generation (we use rule-based)")
    print(f"     * PACE-RAG uses pre-trained semantic embeddings")
    print(f"     * PACE-RAG has Delta Verifier for validation")
    print(f"     * Our data is smaller (149 train vs full MIMIC-IV)")
    
    print(f"\n5. Next Steps to Close the Gap:")
    next_steps = [
        "1. Use larger pre-trained models (all-mpnet-base-v2)",
        "2. Integrate actual LLM (Qwen-7B or similar)",
        "3. Implement Delta Verifier mechanism",
        "4. Expand training data",
        "5. Fine-tune weights on validation set"
    ]
    for step in next_steps:
        print(f"   {step}")
    
    print(f"\n" + "=" * 80)
    print("Conclusion")
    print("=" * 80)
    print(f"\nWe have successfully implemented multiple RAG-based drug recommendation systems.")
    print(f"Best F1 achieved: {best_f1:.4f} (PACE-RAG: {pace_f1:.4f})")
    print(f"Gap: {pace_f1 - best_f1:.4f} ({(pace_f1 - best_f1)/pace_f1*100:.1f}%)")
    print(f"\nTo exceed PACE-RAG, we need:")
    print(f"1. Actual LLM integration for generation")
    print(f"2. Better semantic embeddings")
    print(f"3. More training data")
    print(f"4. Validation mechanism")

if __name__ == "__main__":
    comprehensive_summary()