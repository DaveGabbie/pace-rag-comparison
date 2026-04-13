#!/usr/bin/env python3
"""
改进的 RAG 药物推荐系统
集成 PACE-RAG 的一些关键特性
"""

import json
import re
import ast
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from dataclasses import dataclass
from pathlib import Path
from collections import Counter

@dataclass
class ImprovedDrugRecommendationConfig:
    """改进的配置类"""
    embedding_dim: int = 768
    hidden_dim: int = 256
    retrieval_top_k: int = 7  # 增加检索数量
    similarity_threshold: float = 0.5  # 降低阈值以召回更多结果
    use_semantic_search: bool = True
    use_clinical_rules: bool = True  # 使用临床规则
    use_drug_interactions: bool = True  # 考虑药物相互作用
    random_seed: int = 42

class ImprovedEmbeddingModel:
    """改进的嵌入模型（使用更好的文本表示）"""
    
    def __init__(self, embedding_dim: int = 768):
        self.embedding_dim = embedding_dim
        np.random.seed(42)
        self.embedding_cache = {}
        
        # 疾病关键词嵌入
        self.disease_embeddings = {}
        diseases = [
            'hypertension', 'diabetes', 'heart failure', 'copd', 
            'kidney disease', 'dementia', 'back pain', 'gerd',
            'hyperlipidemia', 'atherosclerotic'
        ]
        for disease in diseases:
            self.disease_embeddings[disease] = self._create_disease_embedding(disease)
    
    def _create_disease_embedding(self, disease: str) -> np.ndarray:
        """为疾病创建嵌入向量"""
        # 基于疾病名称的确定性嵌入
        hash_val = hash(disease) % (2**32)
        np.random.seed(hash_val)
        embedding = np.random.randn(self.embedding_dim)
        return embedding / np.linalg.norm(embedding)
    
    def encode(self, text: str) -> np.ndarray:
        """将文本编码为嵌入向量"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        # 分词并加权平均
        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            # 空文本，返回零向量
            embedding = np.zeros(self.embedding_dim)
        else:
            # 检查是否包含疾病关键词
            embeddings = []
            for word in words:
                if word in self.disease_embeddings:
                    embeddings.append(self.disease_embeddings[word])
                else:
                    # 为普通词创建嵌入
                    hash_val = hash(word) % (2**32)
                    np.random.seed(hash_val)
                    word_emb = np.random.randn(self.embedding_dim)
                    word_emb = word_emb / np.linalg.norm(word_emb)
                    embeddings.append(word_emb)
            
            # 加权平均（疾病关键词权重更高）
            weights = []
            for word in words:
                if word in self.disease_embeddings:
                    weights.append(2.0)  # 疾病关键词权重更高
                else:
                    weights.append(1.0)
            
            weights = np.array(weights)
            embeddings = np.array(embeddings)
            embedding = np.average(embeddings, axis=0, weights=weights)
            embedding = embedding / np.linalg.norm(embedding)  # 归一化
        
        self.embedding_cache[text] = embedding
        return embedding
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """批量编码"""
        return np.array([self.encode(text) for text in texts])

class ClinicalKnowledgeBase:
    """临床知识库"""
    
    def __init__(self):
        # 常见疾病-药物映射
        self.disease_drug_map = {
            'hypertension': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol'],
            'diabetes': ['metformin', 'insulin', 'glipizide', 'sitagliptin'],
            'heart failure': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'copd': ['albuterol', 'tiotropium', 'fluticasone', 'salmeterol'],
            'kidney disease': ['epoetin', 'calcitriol', 'sevelamer'],
            'dementia': ['donepezil', 'memantine', 'rivastigmine'],
            'back pain': ['gabapentin', 'naproxen', 'cyclobenzaprine', 'tramadol'],
            'gerd': ['omeprazole', 'pantoprazole', 'famotidine', 'esomeprazole'],
            'hyperlipidemia': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin'],
            'atherosclerotic': ['aspirin', 'clopidogrel', 'atorvastatin', 'metoprolol']
        }
        
        # 常见药物相互作用（需要避免的组合）
        self.drug_interactions = {
            ('warfarin', 'aspirin'): 'high_bleeding_risk',
            ('ace_inhibitor', 'arb'): 'hyperkalemia_risk',
            ('ssri', 'tramadol'): 'serotonin_syndrome',
            ('metformin', 'contrast_dye'): 'lactic_acidosis'
        }
        
        # 药物类别
        self.drug_classes = {
            'ace_inhibitor': ['lisinopril', 'enalapril', 'ramipril'],
            'arb': ['losartan', 'valsartan', 'irbesartan'],
            'ssri': ['sertraline', 'fluoxetine', 'paroxetine', 'citalopram'],
            'statin': ['atorvastatin', 'simvastatin', 'rosuvastatin'],
            'ppi': ['omeprazole', 'pantoprazole', 'esomeprazole']
        }
    
    def get_drugs_for_disease(self, disease: str) -> List[str]:
        """获取疾病对应的推荐药物"""
        disease_lower = disease.lower()
        for key, drugs in self.disease_drug_map.items():
            if key in disease_lower:
                return drugs
        return []
    
    def check_drug_interactions(self, drug_list: List[str]) -> List[str]:
        """检查药物相互作用"""
        warnings = []
        drug_lower = [d.lower() for d in drug_list]
        
        # 检查具体药物相互作用
        for (drug1, drug2), warning in self.drug_interactions.items():
            if drug1 in drug_lower and drug2 in drug_lower:
                warnings.append(f"Interaction warning: {drug1} + {drug2} - {warning}")
        
        # 检查类别相互作用
        for class1, drugs1 in self.drug_classes.items():
            for class2, drugs2 in self.drug_classes.items():
                if class1 != class2:
                    # 检查是否同时使用两个类别的药物
                    has_class1 = any(d in drug_lower for d in drugs1)
                    has_class2 = any(d in drug_lower for d in drugs2)
                    if has_class1 and has_class2:
                        # 检查是否有已知的类别间相互作用
                        if (class1, class2) in self.drug_interactions:
                            warnings.append(f"Class interaction: {class1} + {class2}")
        
        return warnings

class ImprovedRAGDrugRecommender:
    """改进的 RAG 药物推荐系统"""
    
    def __init__(self, config: ImprovedDrugRecommendationConfig):
        self.config = config
        self.embedding_model = ImprovedEmbeddingModel(config.embedding_dim)
        self.clinical_kb = ClinicalKnowledgeBase()
        self.train_data = None
        self.train_embeddings = None
        self.drug_frequency = {}
        self.patient_drug_map = {}  # 患者ID到药物的映射
        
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
        print("构建改进的检索索引...")
        self.train_data = train_data
        
        # 计算训练数据的嵌入
        diagnoses_list = []
        for idx, row in train_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            diagnoses_text = " ".join(diagnoses)
            diagnoses_list.append(diagnoses_text)
            
            # 保存患者-药物映射
            drugs = self.parse_list_cell(row['prescriptions'])
            patient_id = f"{row['subject_id']}_{row['hadm_id']}"
            self.patient_drug_map[patient_id] = drugs
        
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
        keywords = []
        for diag in diagnoses:
            diag_lower = diag.lower()
            # 扩展关键词提取
            disease_keywords = [
                ('hypertension', 'hypertension'),
                ('high blood pressure', 'hypertension'),
                ('diabetes', 'diabetes'),
                ('type 2 diabetes', 'diabetes'),
                ('heart failure', 'heart failure'),
                ('congestive heart failure', 'heart failure'),
                ('copd', 'copd'),
                ('chronic obstructive', 'copd'),
                ('kidney disease', 'kidney disease'),
                ('chronic kidney', 'kidney disease'),
                ('dementia', 'dementia'),
                ('alzheimer', 'dementia'),
                ('back pain', 'back pain'),
                ('low back pain', 'back pain'),
                ('gerd', 'gerd'),
                ('reflux', 'gerd'),
                ('hyperlipidemia', 'hyperlipidemia'),
                ('high cholesterol', 'hyperlipidemia'),
                ('atherosclerotic', 'atherosclerotic'),
                ('coronary artery', 'atherosclerotic')
            ]
            
            for pattern, keyword in disease_keywords:
                if pattern in diag_lower:
                    keywords.append(keyword)
        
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
    
    def apply_clinical_rules(self, diagnoses: List[str], base_recommendations: List[str]) -> List[str]:
        """应用临床规则优化推荐"""
        if not self.config.use_clinical_rules:
            return base_recommendations
        
        recommendations = base_recommendations.copy()
        
        # 1. 根据疾病添加必要药物
        for diag in diagnoses:
            clinical_drugs = self.clinical_kb.get_drugs_for_disease(diag)
            for drug in clinical_drugs:
                drug_norm = self.normalize_drug_name(drug)
                if drug_norm not in recommendations:
                    recommendations.append(drug_norm)
        
        # 2. 检查药物相互作用
        if self.config.use_drug_interactions:
            warnings = self.clinical_kb.check_drug_interactions(recommendations)
            if warnings:
                print(f"药物相互作用警告: {warnings}")
                # 这里可以实现更复杂的交互处理逻辑
        
        return recommendations
    
    def recommend_drugs(self, patient_diagnoses: List[str], top_n: int = 5) -> List[str]:
        """为患者推荐药物（改进版）"""
        # 1. 提取焦点关键词
        focus_keywords = self.extract_focus_keywords(patient_diagnoses)
        
        # 2. 检索相似患者
        similar_patients = self.retrieve_similar_patients(patient_diagnoses)
        
        # 3. 分析治疗模式
        if similar_patients:
            treatment_patterns = self.analyze_treatment_patterns(similar_patients, focus_keywords)
            # 基于相似患者推荐
            base_recommendations = []
            for drug, freq in treatment_patterns['top_drugs']:
                if freq >= 0.3:  # 至少30%的相似患者使用
                    base_recommendations.append(drug)
                if len(base_recommendations) >= top_n:
                    break
        else:
            base_recommendations = []
        
        # 4. 应用临床规则
        recommendations = self.apply_clinical_rules(patient_diagnoses, base_recommendations)
        
        # 5. 如果推荐不足，补充常见药物
        if len(recommendations) < top_n:
            sorted_drugs = sorted(self.drug_frequency.items(), key=lambda x: x[1], reverse=True)
            for drug, _ in sorted_drugs:
                if drug not in recommendations:
                    recommendations.append(drug)
                if len(recommendations) >= top_n:
                    break
        
        return recommendations[:top_n]
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估模型性能"""
        print("开始评估（改进版）...")
        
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
    parser = argparse.ArgumentParser(description="Improved RAG Drug Recommendation System")
    parser.add_argument("--train_data", type=str, default="data/mimic_train.csv", help="训练数据路径")
    parser.add_argument("--test_data", type=str, default="data/mimic_test.csv", help="测试数据路径")
    parser.add_argument("--output_file", type=str, default="results/improved_rag_results.json", help="输出文件路径")
    parser.add_argument("--retrieval_top_k", type=int, default=7, help="检索数量")
    parser.add_argument("--similarity_threshold", type=float, default=0.5, help="相似度阈值")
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
    config = ImprovedDrugRecommendationConfig(
        retrieval_top_k=args.retrieval_top_k,
        similarity_threshold=args.similarity_threshold,
        use_clinical_rules=True,
        use_drug_interactions=True,
        random_seed=42
    )
    
    # 创建推荐系统
    recommender = ImprovedRAGDrugRecommender(config)
    
    # 构建索引
    recommender.build_index(train_data)
    
    # 评估
    results = recommender.evaluate(test_data)
    
    # 保存结果
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n评估结果（改进版）:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()