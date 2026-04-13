#!/usr/bin/env python3
"""
使用预训练语义嵌入模型的 RAG 药物推荐系统
基于 sentence-transformers
"""

import json
import re
import ast
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

@dataclass
class SemanticRAGConfig:
    """语义 RAG 配置"""
    # 模型配置
    embedding_model: str = "all-MiniLM-L6-v2"  # 轻量级预训练模型
    embedding_dim: int = 384  # all-MiniLM-L6-v2 的嵌入维度
    
    # 检索配置
    retrieval_top_k: int = 10
    similarity_threshold: float = 0.3
    
    # 生成配置
    max_recommendations: int = 10
    min_confidence: float = 0.1
    
    # 验证配置
    enable_verifier: bool = True
    verifier_threshold: float = 0.5
    
    random_seed: int = 42

class SemanticEmbeddingModel:
    """预训练语义嵌入模型"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.embedding_cache = {}
        
        # 尝试加载模型
        try:
            from sentence_transformers import SentenceTransformer
            print(f"加载预训练模型: {model_name}")
            self.model = SentenceTransformer(model_name)
            print(f"模型加载成功，嵌入维度: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            print(f"加载模型失败: {e}")
            print("使用备用嵌入方法...")
            self.model = None
    
    def encode(self, text: str) -> np.ndarray:
        """将文本编码为嵌入向量"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        if self.model is not None:
            # 使用预训练模型
            embedding = self.model.encode(text, convert_to_numpy=True)
        else:
            # 备用方法：简单的TF-IDF风格嵌入
            embedding = self._fallback_encode(text)
        
        self.embedding_cache[text] = embedding
        return embedding
    
    def encode_batch(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """批量编码"""
        if self.model is not None:
            return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=show_progress)
        else:
            return np.array([self._fallback_encode(text) for text in texts])
    
    def _fallback_encode(self, text: str) -> np.ndarray:
        """备用编码方法"""
        # 简单的词袋嵌入
        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return np.zeros(384)  # 默认维度
        
        # 创建简单的哈希嵌入
        np.random.seed(hash(text) % (2**32))
        embedding = np.random.randn(384)
        return embedding / np.linalg.norm(embedding)
    
    def get_embedding_dim(self) -> int:
        """获取嵌入维度"""
        if self.model is not None:
            return self.model.get_sentence_embedding_dimension()
        return 384

class DrugInteractionVerifier:
    """药物相互作用验证器"""
    
    def __init__(self):
        # 常见药物相互作用
        self.interactions = {
            ('warfarin', 'aspirin'): {'severity': 'high', 'effect': 'increased bleeding risk'},
            ('ace_inhibitor', 'arb'): {'severity': 'high', 'effect': 'hyperkalemia risk'},
            ('ssri', 'tramadol'): {'severity': 'high', 'effect': 'serotonin syndrome'},
            ('metformin', 'contrast_dye'): {'severity': 'high', 'effect': 'lactic acidosis'},
            ('statin', 'gemfibrozil'): {'severity': 'medium', 'effect': 'rhabdomyolysis risk'},
            ('digoxin', 'amiodarone'): {'severity': 'medium', 'effect': 'digoxin toxicity'},
            ('lithium', 'nsaid'): {'severity': 'medium', 'effect': 'lithium toxicity'},
            ('methotrexate', 'nsaid'): {'severity': 'high', 'effect': 'methotrexate toxicity'},
        }
        
        # 药物类别
        self.drug_classes = {
            'ace_inhibitor': ['lisinopril', 'enalapril', 'ramipril', 'benazepril'],
            'arb': ['losartan', 'valsartan', 'irbesartan', 'candesartan'],
            'ssri': ['sertraline', 'fluoxetine', 'paroxetine', 'citalopram', 'escitalopram'],
            'statin': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin'],
            'ppi': ['omeprazole', 'pantoprazole', 'esomeprazole', 'lansoprazole'],
            'nsaid': ['ibuprofen', 'naproxen', 'diclofenac', 'celecoxib'],
            'beta_blocker': ['metoprolol', 'atenolol', 'propranolol', 'carvedilol'],
            'calcium_channel_blocker': ['amlodipine', 'nifedipine', 'diltiazem', 'verapamil'],
            'diuretic': ['hydrochlorothiazide', 'furosemide', 'spironolactone', 'triamterene'],
            'opioid': ['tramadol', 'oxycodone', 'hydrocodone', 'morphine']
        }
    
    def get_drug_class(self, drug: str) -> Optional[str]:
        """获取药物类别"""
        drug_lower = drug.lower()
        for drug_class, drugs in self.drug_classes.items():
            if drug_lower in drugs:
                return drug_class
        return None
    
    def verify_prescription(self, drug_list: List[str]) -> Dict:
        """验证处方合理性"""
        warnings = []
        suggestions = []
        
        drug_lower = [d.lower() for d in drug_list]
        
        # 检查具体药物相互作用
        for (drug1, drug2), interaction in self.interactions.items():
            if drug1 in drug_lower and drug2 in drug_lower:
                warnings.append({
                    'type': 'drug_interaction',
                    'drugs': [drug1, drug2],
                    'severity': interaction['severity'],
                    'effect': interaction['effect'],
                    'suggestion': f"Consider alternative to {drug1} or {drug2}"
                })
        
        # 检查重复用药
        drug_counts = Counter(drug_lower)
        for drug, count in drug_counts.items():
            if count > 1:
                warnings.append({
                    'type': 'duplicate_drug',
                    'drug': drug,
                    'count': count,
                    'suggestion': f"Remove duplicate {drug}"
                })
        
        # 计算合理性分数
        if not warnings:
            score = 1.0
        else:
            penalty = 0
            for warning in warnings:
                if warning['severity'] == 'high':
                    penalty += 0.3
                elif warning['severity'] == 'medium':
                    penalty += 0.2
                else:
                    penalty += 0.1
            score = max(0, 1.0 - penalty)
        
        return {
            'warnings': warnings,
            'suggestions': suggestions,
            'rationality_score': score,
            'is_rational': score >= 0.7
        }

class SemanticRAGDrugRecommender:
    """使用预训练语义嵌入的 RAG 药物推荐系统"""
    
    def __init__(self, config: SemanticRAGConfig):
        self.config = config
        self.embedding_model = SemanticEmbeddingModel(config.embedding_model)
        self.verifier = DrugInteractionVerifier()
        self.train_data = None
        self.train_embeddings = None
        self.drug_frequency = {}
        self.patient_drug_map = {}
        self.diagnosis_embeddings = {}
        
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
    
    def prepare_text_for_embedding(self, diagnoses: List[str]) -> str:
        """准备用于嵌入的文本"""
        # 将诊断代码转换为更易读的文本
        diagnosis_texts = []
        for diag in diagnoses:
            # 简单的诊断代码映射
            diag_str = str(diag)
            if diag_str.startswith('I'):  # ICD-10 循环系统疾病
                diagnosis_texts.append(f"cardiovascular {diag_str}")
            elif diag_str.startswith('E'):  # 内分泌、营养和代谢疾病
                diagnosis_texts.append(f"endocrine {diag_str}")
            elif diag_str.startswith('J'):  # 呼吸系统疾病
                diagnosis_texts.append(f"respiratory {diag_str}")
            elif diag_str.startswith('K'):  # 消化系统疾病
                diagnosis_texts.append(f"gastrointestinal {diag_str}")
            elif diag_str.startswith('N'):  # 泌尿生殖系统疾病
                diagnosis_texts.append(f"genitourinary {diag_str}")
            elif diag_str.startswith('C'):  # 肿瘤
                diagnosis_texts.append(f"neoplasm {diag_str}")
            elif diag_str.startswith('F'):  # 精神和行为障碍
                diagnosis_texts.append(f"mental {diag_str}")
            elif diag_str.startswith('G'):  # 神经系统疾病
                diagnosis_texts.append(f"neurological {diag_str}")
            elif diag_str.startswith('M'):  # 肌肉骨骼系统和结缔组织疾病
                diagnosis_texts.append(f"musculoskeletal {diag_str}")
            else:
                diagnosis_texts.append(f"condition {diag_str}")
        
        return " ".join(diagnosis_texts)
    
    def build_index(self, train_data: pd.DataFrame):
        """构建检索索引"""
        print("构建语义检索索引...")
        self.train_data = train_data
        
        # 准备诊断文本
        diagnosis_texts = []
        for idx, row in train_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            text = self.prepare_text_for_embedding(diagnoses)
            diagnosis_texts.append(text)
            
            # 保存患者-药物映射
            drugs = self.parse_list_cell(row['prescriptions'])
            patient_id = f"{row['subject_id']}_{row['hadm_id']}"
            self.patient_drug_map[patient_id] = drugs
        
        # 批量编码
        print("编码诊断文本...")
        self.train_embeddings = self.embedding_model.encode_batch(diagnosis_texts, show_progress=True)
        
        # 统计药物频率
        self.drug_frequency = {}
        for _, row in train_data.iterrows():
            drugs = self.parse_list_cell(row['prescriptions'])
            for drug in drugs:
                drug_norm = self.normalize_drug_name(drug)
                self.drug_frequency[drug_norm] = self.drug_frequency.get(drug_norm, 0) + 1
        
        print(f"索引构建完成: {len(train_data)} 条训练记录")
        print(f"嵌入维度: {self.train_embeddings.shape[1]}")
    
    def retrieve_similar_patients(self, query_diagnoses: List[str], top_k: int = None) -> List[Dict]:
        """检索相似患者"""
        if top_k is None:
            top_k = self.config.retrieval_top_k
        
        # 准备查询文本
        query_text = self.prepare_text_for_embedding(query_diagnoses)
        
        # 编码查询
        query_embedding = self.embedding_model.encode(query_text)
        
        # 计算余弦相似度
        # 归一化嵌入
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        train_norms = self.train_embeddings / np.linalg.norm(self.train_embeddings, axis=1, keepdims=True)
        
        # 计算相似度
        similarities = np.dot(train_norms, query_norm)
        
        # 获取 top-k 相似患者
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        similar_patients = []
        for idx in top_indices:
            if similarities[idx] >= self.config.similarity_threshold:
                patient_data = self.train_data.iloc[idx].to_dict()
                patient_data['similarity'] = float(similarities[idx])
                patient_data['index'] = int(idx)
                similar_patients.append(patient_data)
        
        return similar_patients
    
    def analyze_drug_patterns(self, similar_patients: List[Dict]) -> Dict:
        """分析药物模式"""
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
            'top_drugs': sorted_drugs[:20],
            'total_patients': total_patients
        }
    
    def recommend_drugs(self, patient_diagnoses: List[str]) -> Dict:
        """为患者推荐药物"""
        # 1. 检索相似患者
        similar_patients = self.retrieve_similar_patients(patient_diagnoses)
        
        if not similar_patients:
            # 如果没有相似患者，返回常见药物
            sorted_drugs = sorted(self.drug_frequency.items(), key=lambda x: x[1], reverse=True)
            recommendations = [drug for drug, _ in sorted_drugs[:self.config.max_recommendations]]
            
            verification = self.verifier.verify_prescription(recommendations)
            
            return {
                'recommendations': recommendations,
                'similar_patients': [],
                'drug_patterns': {},
                'verification': verification,
                'method': 'frequency_based'
            }
        
        # 2. 分析药物模式
        drug_patterns = self.analyze_drug_patterns(similar_patients)
        
        # 3. 生成推荐
        recommendations = []
        for drug, freq in drug_patterns['top_drugs']:
            if freq >= self.config.min_confidence:
                recommendations.append(drug)
            if len(recommendations) >= self.config.max_recommendations:
                break
        
        # 4. 验证推荐
        if self.config.enable_verifier:
            verification = self.verifier.verify_prescription(recommendations)
        else:
            verification = {'rationality_score': 1.0, 'warnings': []}
        
        return {
            'recommendations': recommendations,
            'similar_patients': [p.get('index') for p in similar_patients[:5]],
            'drug_patterns': drug_patterns,
            'verification': verification,
            'method': 'semantic_similarity'
        }
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估模型性能"""
        print("开始语义 RAG 评估...")
        
        all_f1 = []
        all_precision = []
        all_recall = []
        all_rationality_scores = []
        
        results = []
        
        for idx, row in test_data.iterrows():
            # 解析诊断和处方
            diagnoses = self.parse_list_cell(row['diagnoses'])
            ground_truth = self.parse_list_cell(row['prescriptions'])
            
            if not ground_truth:
                continue
            
            # 推荐药物
            recommendation_result = self.recommend_drugs(diagnoses)
            predicted = recommendation_result['recommendations']
            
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
            
            # 记录合理性分数
            rationality_score = recommendation_result['verification']['rationality_score']
            all_rationality_scores.append(rationality_score)
            
            results.append({
                'subject_id': row['subject_id'],
                'hadm_id': row['hadm_id'],
                'diagnoses': diagnoses,
                'ground_truth': ground_truth,
                'predicted': predicted,
                'f1': f1,
                'precision': precision,
                'recall': recall,
                'rationality_score': rationality_score,
                'method': recommendation_result['method']
            })
        
        # 计算宏平均
        macro_f1 = np.mean(all_f1) if all_f1 else 0.0
        macro_precision = np.mean(all_precision) if all_precision else 0.0
        macro_recall = np.mean(all_recall) if all_recall else 0.0
        avg_rationality = np.mean(all_rationality_scores) if all_rationality_scores else 0.0
        
        summary = {
            'num_samples': len(results),
            'macro_f1': round(macro_f1, 4),
            'macro_precision': round(macro_precision, 4),
            'macro_recall': round(macro_recall, 4),
            'avg_rationality_score': round(avg_rationality, 4),
            'results': results
        }
        
        return summary

def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description="Semantic RAG Drug Recommendation System")
    parser.add_argument("--train_data", type=str, default="real_data_sample/mimic_train.csv", help="训练数据路径")
    parser.add_argument("--test_data", type=str, default="real_data_sample/mimic_test.csv", help="测试数据路径")
    parser.add_argument("--output_file", type=str, default="results/semantic_rag_results.json", help="输出文件路径")
    parser.add_argument("--embedding_model", type=str, default="all-MiniLM-L6-v2", help="预训练嵌入模型")
    parser.add_argument("--retrieval_top_k", type=int, default=10, help="检索数量")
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
    config = SemanticRAGConfig(
        embedding_model=args.embedding_model,
        retrieval_top_k=args.retrieval_top_k,
        enable_verifier=True,
        random_seed=42
    )
    
    # 创建推荐系统
    recommender = SemanticRAGDrugRecommender(config)
    
    # 构建索引
    recommender.build_index(train_data)
    
    # 评估
    results = recommender.evaluate(test_data)
    
    # 保存结果
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n语义 RAG 评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"平均合理性分数: {results['avg_rationality_score']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()