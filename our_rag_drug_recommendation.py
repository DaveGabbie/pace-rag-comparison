#!/usr/bin/env python3
"""
我们的 RAG 药物推荐系统
基于 CausalRAG 架构，适配药物推荐任务
"""

import json
import re
import ast
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from dataclasses import dataclass
from pathlib import Path

@dataclass
class DrugRecommendationConfig:
    """配置类"""
    embedding_dim: int = 768
    hidden_dim: int = 256
    retrieval_top_k: int = 5
    similarity_threshold: float = 0.7
    use_semantic_search: bool = True
    random_seed: int = 42

class SimpleEmbeddingModel:
    """简单的嵌入模型（模拟）"""
    
    def __init__(self, embedding_dim: int = 768):
        self.embedding_dim = embedding_dim
        np.random.seed(42)
        # 预计算的嵌入向量缓存
        self.embedding_cache = {}
    
    def encode(self, text: str) -> np.ndarray:
        """将文本编码为嵌入向量"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        # 简单的哈希嵌入（实际应用中应使用预训练模型）
        # 这里为了演示，使用确定性随机嵌入
        hash_val = hash(text) % (2**32)
        np.random.seed(hash_val)
        embedding = np.random.randn(self.embedding_dim)
        embedding = embedding / np.linalg.norm(embedding)  # 归一化
        
        self.embedding_cache[text] = embedding
        return embedding
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """批量编码"""
        return np.array([self.encode(text) for text in texts])

class RAGDrugRecommender:
    """基于 RAG 的药物推荐系统"""
    
    def __init__(self, config: DrugRecommendationConfig):
        self.config = config
        self.embedding_model = SimpleEmbeddingModel(config.embedding_dim)
        self.train_data = None
        self.train_embeddings = None
        self.drug_frequency = {}
        
    def normalize_drug_name(self, name: str) -> str:
        """标准化药物名称"""
        cleaned = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
        return " ".join(cleaned.split())
    
    def parse_list_cell(self, value) -> List[str]:
        """解析列表格式的单元格"""
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        if value is None:
            return []
        text = str(value).strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except:
            pass
        return [p.strip() for p in text.split(",") if p.strip()]
    
    def build_index(self, train_data: pd.DataFrame):
        """构建检索索引"""
        print("构建检索索引...")
        self.train_data = train_data
        
        # 计算训练数据的嵌入
        diagnoses_list = []
        for _, row in train_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            diagnoses_text = " ".join(diagnoses)
            diagnoses_list.append(diagnoses_text)
        
        self.train_embeddings = self.embedding_model.encode_batch(diagnoses_list)
        
        # 统计药物频率
        self.drug_frequency = {}
        for _, row in train_data.iterrows():
            drugs = self.parse_list_cell(row['prescriptions'])
            for drug in drugs:
                drug_norm = self.normalize_drug_name(drug)
                self.drug_frequency[drug_norm] = self.drug_frequency.get(drug_norm, 0) + 1
        
        print(f"索引构建完成: {len(train_data)} 条训练记录")
    
    def retrieve_similar_patients(self, query_diagnoses: List[str], top_k: int = None) -> List[Dict]:
        """检索相似患者"""
        if top_k is None:
            top_k = self.config.retrieval_top_k
        
        # 编码查询诊断
        query_text = " ".join(query_diagnoses)
        query_embedding = self.embedding_model.encode(query_text)
        
        # 计算相似度
        similarities = np.dot(self.train_embeddings, query_embedding)
        
        # 获取 top-k 相似患者
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        similar_patients = []
        for idx in top_indices:
            if similarities[idx] >= self.config.similarity_threshold:
                patient_data = self.train_data.iloc[idx].to_dict()
                patient_data['similarity'] = float(similarities[idx])
                similar_patients.append(patient_data)
        
        return similar_patients
    
    def extract_focus_keywords(self, diagnoses: List[str]) -> List[str]:
        """提取临床焦点关键词"""
        # 简单的关键词提取（实际应用中可以使用更复杂的NLP方法）
        keywords = []
        for diag in diagnoses:
            # 提取主要疾病名称
            diag_lower = diag.lower()
            if 'hypertension' in diag_lower:
                keywords.append('hypertension')
            if 'diabetes' in diag_lower:
                keywords.append('diabetes')
            if 'heart failure' in diag_lower:
                keywords.append('heart failure')
            if 'copd' in diag_lower:
                keywords.append('copd')
            if 'ckd' in diag_lower or 'kidney' in diag_lower:
                keywords.append('kidney disease')
        
        # 去重
        return list(set(keywords))
    
    def analyze_treatment_patterns(self, similar_patients: List[Dict], focus_keywords: List[str]) -> Dict:
        """分析相似患者的治疗模式"""
        drug_counts = {}
        total_patients = len(similar_patients)
        
        for patient in similar_patients:
            drugs = self.parse_list_cell(patient.get('prescriptions', []))
            for drug in drugs:
                drug_norm = self.normalize_drug_name(drug)
                drug_counts[drug_norm] = drug_counts.get(drug_norm, 0) + 1
        
        # 计算药物频率
        drug_frequencies = {drug: count/total_patients for drug, count in drug_counts.items()}
        
        # 按频率排序
        sorted_drugs = sorted(drug_frequencies.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'drug_frequencies': drug_frequencies,
            'top_drugs': sorted_drugs[:10],
            'total_patients': total_patients
        }
    
    def recommend_drugs(self, patient_diagnoses: List[str], top_n: int = 5) -> List[str]:
        """为患者推荐药物"""
        # 1. 提取焦点关键词
        focus_keywords = self.extract_focus_keywords(patient_diagnoses)
        
        # 2. 检索相似患者
        similar_patients = self.retrieve_similar_patients(patient_diagnoses)
        
        if not similar_patients:
            # 如果没有相似患者，返回常见药物
            sorted_drugs = sorted(self.drug_frequency.items(), key=lambda x: x[1], reverse=True)
            return [drug for drug, _ in sorted_drugs[:top_n]]
        
        # 3. 分析治疗模式
        treatment_patterns = self.analyze_treatment_patterns(similar_patients, focus_keywords)
        
        # 4. 生成推荐
        recommended_drugs = []
        for drug, freq in treatment_patterns['top_drugs']:
            if freq >= 0.3:  # 至少30%的相似患者使用
                recommended_drugs.append(drug)
            if len(recommended_drugs) >= top_n:
                break
        
        # 如果推荐不足，补充常见药物
        if len(recommended_drugs) < top_n:
            sorted_drugs = sorted(self.drug_frequency.items(), key=lambda x: x[1], reverse=True)
            for drug, _ in sorted_drugs:
                if drug not in recommended_drugs:
                    recommended_drugs.append(drug)
                if len(recommended_drugs) >= top_n:
                    break
        
        return recommended_drugs[:top_n]
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估模型性能"""
        print("开始评估...")
        
        all_f1 = []
        all_precision = []
        all_recall = []
        
        results = []
        
        for idx, row in test_data.iterrows():
            # 解析诊断和处方
            diagnoses = self.parse_list_cell(row['diagnoses'])
            ground_truth = self.parse_list_cell(row['prescriptions'])
            
            if not ground_truth:
                continue
            
            # 推荐药物
            predicted = self.recommend_drugs(diagnoses, top_n=len(ground_truth))
            
            # 计算指标
            gt_norm = {self.normalize_drug_name(d) for d in ground_truth}
            pred_norm = {self.normalize_drug_name(d) for d in predicted}
            
            tp = len(gt_norm & pred_norm)
            fp = len(pred_norm - gt_norm)
            fn = len(gt_norm - pred_norm)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            all_f1.append(f1)
            all_precision.append(precision)
            all_recall.append(recall)
            
            results.append({
                'subject_id': row['subject_id'],
                'hadm_id': row['hadm_id'],
                'diagnoses': diagnoses,
                'ground_truth': ground_truth,
                'predicted': predicted,
                'f1': f1,
                'precision': precision,
                'recall': recall
            })
        
        # 计算宏平均
        macro_f1 = np.mean(all_f1) if all_f1 else 0.0
        macro_precision = np.mean(all_precision) if all_precision else 0.0
        macro_recall = np.mean(all_recall) if all_recall else 0.0
        
        summary = {
            'num_samples': len(results),
            'macro_f1': round(macro_f1, 4),
            'macro_precision': round(macro_precision, 4),
            'macro_recall': round(macro_recall, 4),
            'results': results
        }
        
        return summary

def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description="Our RAG Drug Recommendation System")
    parser.add_argument("--train_data", type=str, default="data/mimic_train.csv", help="训练数据路径")
    parser.add_argument("--test_data", type=str, default="data/mimic_test.csv", help="测试数据路径")
    parser.add_argument("--output_file", type=str, default="results/our_rag_results.json", help="输出文件路径")
    parser.add_argument("--retrieval_top_k", type=int, default=5, help="检索数量")
    parser.add_argument("--similarity_threshold", type=float, default=0.7, help="相似度阈值")
    args = parser.parse_args()
    
    # 创建输出目录
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    # 加载数据
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data)} 条记录")
    print(f"测试数据: {len(test_data)} 条记录")
    
    # 创建配置
    config = DrugRecommendationConfig(
        retrieval_top_k=args.retrieval_top_k,
        similarity_threshold=args.similarity_threshold,
        random_seed=42
    )
    
    # 创建推荐系统
    recommender = RAGDrugRecommender(config)
    
    # 构建索引
    recommender.build_index(train_data)
    
    # 评估
    results = recommender.evaluate(test_data)
    
    # 保存结果
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()