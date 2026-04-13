#!/usr/bin/env python3
"""
融合因果推理图、RAG和多轮迭代的药物推荐系统
目标：超过PACE-RAG的F1值
"""

import json
import re
import ast
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field
from pathlib import Path
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

@dataclass
class CausalRAGFusionConfig:
    """融合系统配置"""
    # 因果推理配置
    causal_weight: float = 0.4  # 因果推理权重
    rag_weight: float = 0.4     # RAG权重
    frequency_weight: float = 0.2  # 频率统计权重
    
    # 检索配置
    retrieval_top_k: int = 15
    similarity_threshold: float = 0.25
    
    # 多轮配置
    num_rounds: int = 3
    expansion_per_round: int = 3  # 每轮扩展的药物数量
    
    # 生成配置
    max_recommendations: int = 15
    min_confidence: float = 0.05  # 降低阈值以提高召回率
    
    # 验证配置
    enable_verifier: bool = True
    
    random_seed: int = 42

class CausalGraphBuilder:
    """因果推理图构建器"""
    
    def __init__(self):
        # 疾病-药物因果关系（基于临床指南）
        self.disease_drug_causality = {
            # 心血管疾病
            'I10': {'drugs': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide'], 'strength': 0.9},
            'I2510': {'drugs': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'nitroglycerin'], 'strength': 0.95},
            'I509': {'drugs': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'], 'strength': 0.9},
            'I4891': {'drugs': ['warfarin', 'apixaban', 'metoprolol', 'diltiazem'], 'strength': 0.85},
            
            # 内分泌疾病
            'E119': {'drugs': ['metformin', 'glipizide', 'sitagliptin', 'insulin'], 'strength': 0.95},
            'E785': {'drugs': ['atorvastatin', 'simvastatin', 'rosuvastatin'], 'strength': 0.9},
            'E039': {'drugs': ['levothyroxine'], 'strength': 0.95},
            
            # 呼吸系统疾病
            'J449': {'drugs': ['albuterol', 'tiotropium', 'fluticasone', 'prednisone'], 'strength': 0.9},
            'J45909': {'drugs': ['albuterol', 'fluticasone', 'montelukast'], 'strength': 0.9},
            
            # 消化系统疾病
            'K219': {'drugs': ['omeprazole', 'pantoprazole', 'famotidine'], 'strength': 0.9},
            
            # 精神疾病
            'F329': {'drugs': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine'], 'strength': 0.85},
            'F419': {'drugs': ['sertraline', 'buspirone', 'alprazolam'], 'strength': 0.8},
            
            # 肾脏疾病
            'N179': {'drugs': ['furosemide', 'sodium_bicarbonate', 'calcium_carbonate'], 'strength': 0.85},
            'N189': {'drugs': ['epoetin', 'calcitriol', 'sevelamer'], 'strength': 0.85},
            
            # 感染
            'A419': {'drugs': ['vancomycin', 'piperacillin_tazobactam', 'meropenem'], 'strength': 0.9},
            
            # 疼痛
            'M545': {'drugs': ['acetaminophen', 'ibuprofen', 'gabapentin', 'tramadol'], 'strength': 0.8},
        }
        
        # 药物协同效应
        self.drug_synergies = {
            ('lisinopril', 'hydrochlorothiazide'): 0.9,  # ACE+利尿剂
            ('aspirin', 'clopidogrel'): 0.85,  # 双抗血小板
            ('metformin', 'sitagliptin'): 0.8,  # 糖尿病联合
            ('albuterol', 'fluticasone'): 0.85,  # COPD/哮喘联合
            ('furosemide', 'spironolactone'): 0.8,  # 心衰联合利尿
        }
        
        # 药物冲突
        self.drug_conflicts = {
            ('warfarin', 'aspirin'): -0.7,  # 出血风险
            ('ace_inhibitor', 'arb'): -0.8,  # 高钾风险
            ('ssri', 'tramadol'): -0.6,  # 5-羟色胺综合征
        }
        
        # 药物类别
        self.drug_classes = {
            'ace_inhibitor': ['lisinopril', 'enalapril', 'ramipril'],
            'arb': ['losartan', 'valsartan', 'irbesartan'],
            'ssri': ['sertraline', 'fluoxetine', 'paroxetine', 'escitalopram'],
            'statin': ['atorvastatin', 'simvastatin', 'rosuvastatin'],
            'beta_blocker': ['metoprolol', 'atenolol', 'carvedilol'],
            'diuretic': ['hydrochlorothiazide', 'furosemide', 'spironolactone'],
        }
    
    def get_causal_drugs(self, icd_codes: List[str]) -> Dict[str, float]:
        """获取因果推理推荐的药物"""
        drug_scores = defaultdict(float)
        
        for code in icd_codes:
            code_str = str(code)
            
            # 精确匹配
            if code_str in self.disease_drug_causality:
                info = self.disease_drug_causality[code_str]
                for drug in info['drugs']:
                    drug_scores[drug] += info['strength']
            else:
                # 前缀匹配（ICD-10类别）
                for disease_code, info in self.disease_drug_causality.items():
                    if code_str.startswith(disease_code[:3]):
                        for drug in info['drugs']:
                            drug_scores[drug] += info['strength'] * 0.7
                        break
        
        return dict(drug_scores)
    
    def adjust_for_synergies(self, drug_scores: Dict[str, float]) -> Dict[str, float]:
        """根据药物协同效应调整分数"""
        adjusted_scores = drug_scores.copy()
        drug_list = list(drug_scores.keys())
        
        for i, drug1 in enumerate(drug_list):
            for drug2 in drug_list[i+1:]:
                # 检查协同效应
                if (drug1, drug2) in self.drug_synergies:
                    boost = self.drug_synergies[(drug1, drug2)]
                    adjusted_scores[drug1] *= (1 + boost * 0.2)
                    adjusted_scores[drug2] *= (1 + boost * 0.2)
                elif (drug2, drug1) in self.drug_synergies:
                    boost = self.drug_synergies[(drug2, drug1)]
                    adjusted_scores[drug1] *= (1 + boost * 0.2)
                    adjusted_scores[drug2] *= (1 + boost * 0.2)
                
                # 检查冲突
                if (drug1, drug2) in self.drug_conflicts:
                    penalty = abs(self.drug_conflicts[(drug1, drug2)])
                    adjusted_scores[drug1] *= (1 - penalty * 0.3)
                    adjusted_scores[drug2] *= (1 - penalty * 0.3)
                elif (drug2, drug1) in self.drug_conflicts:
                    penalty = abs(self.drug_conflicts[(drug2, drug1)])
                    adjusted_scores[drug1] *= (1 - penalty * 0.3)
                    adjusted_scores[drug2] *= (1 - penalty * 0.3)
        
        return adjusted_scores

class EnhancedSemanticEmbedding:
    """增强的语义嵌入模型"""
    
    def __init__(self, embedding_dim: int = 512):
        self.embedding_dim = embedding_dim
        self.embedding_cache = {}
        
        # 直接使用离线嵌入（避免网络超时）
        self.model = None
        print("使用离线语义嵌入模型")
    
    def encode(self, text: str) -> np.ndarray:
        """编码文本"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        if self.model is not None:
            embedding = self.model.encode(text, convert_to_numpy=True)
        else:
            embedding = self._offline_encode(text)
        
        self.embedding_cache[text] = embedding
        return embedding
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """批量编码"""
        if self.model is not None:
            return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        else:
            return np.array([self._offline_encode(text) for text in texts])
    
    def _offline_encode(self, text: str) -> np.ndarray:
        """离线编码"""
        # 基于关键词的编码
        keywords = self._extract_keywords(text)
        if not keywords:
            return np.zeros(self.embedding_dim)
        
        embeddings = []
        for keyword in keywords:
            np.random.seed(hash(keyword) % (2**32))
            emb = np.random.randn(self.embedding_dim)
            emb = emb / np.linalg.norm(emb)
            embeddings.append(emb)
        
        result = np.mean(embeddings, axis=0)
        return result / np.linalg.norm(result)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词"""
        # ICD代码和医学术语
        words = re.findall(r'\b[A-Z]?\d+\.?\d*\b|\b[a-z]+\b', text.lower())
        return [w for w in words if len(w) > 1]

class MultiRoundFusionGenerator:
    """多轮融合生成器"""
    
    def __init__(self, config: CausalRAGFusionConfig):
        self.config = config
        self.causal_graph = CausalGraphBuilder()
    
    def generate_recommendations(self, 
                                 patient_diagnoses: List[str],
                                 causal_drugs: Dict[str, float],
                                 rag_drugs: Dict[str, float],
                                 frequency_drugs: Dict[str, float]) -> List[str]:
        """融合生成推荐"""
        
        # 归一化各来源的分数
        causal_normalized = self._normalize_scores(causal_drugs)
        rag_normalized = self._normalize_scores(rag_drugs)
        frequency_normalized = self._normalize_scores(frequency_drugs)
        
        # 融合分数
        all_drugs = set(causal_normalized.keys()) | set(rag_normalized.keys()) | set(frequency_normalized.keys())
        
        fused_scores = {}
        for drug in all_drugs:
            causal_score = causal_normalized.get(drug, 0)
            rag_score = rag_normalized.get(drug, 0)
            freq_score = frequency_normalized.get(drug, 0)
            
            # 加权融合
            fused_score = (
                self.config.causal_weight * causal_score +
                self.config.rag_weight * rag_score +
                self.config.frequency_weight * freq_score
            )
            
            # 额外加成：如果多个来源都推荐
            sources_count = sum([1 for s in [causal_score, rag_score, freq_score] if s > 0])
            if sources_count >= 2:
                fused_score *= 1.3
            if sources_count == 3:
                fused_score *= 1.5
            
            fused_scores[drug] = fused_score
        
        # 根据融合分数排序
        sorted_drugs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 返回 top 药物
        return [drug for drug, score in sorted_drugs if score > 0][:self.config.max_recommendations]
    
    def _normalize_scores(self, scores: Dict[str, float]) -> Dict[str, float]:
        """归一化分数"""
        if not scores:
            return {}
        
        max_score = max(scores.values()) if scores else 1
        if max_score == 0:
            max_score = 1
        
        return {drug: score / max_score for drug, score in scores.items()}

class CausalRAGFusionSystem:
    """融合因果推理、RAG和多轮迭代的系统"""
    
    def __init__(self, config: CausalRAGFusionConfig):
        self.config = config
        self.embedding_model = EnhancedSemanticEmbedding()
        self.causal_graph = CausalGraphBuilder()
        self.generator = MultiRoundFusionGenerator(config)
        
        self.train_data = None
        self.train_embeddings = None
        self.drug_frequency = {}
        self.patient_drug_map = {}
    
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
        """构建索引"""
        print("构建融合系统索引...")
        self.train_data = train_data
        
        # 准备诊断文本
        diagnosis_texts = []
        for idx, row in train_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            text = " ".join([str(d) for d in diagnoses])
            diagnosis_texts.append(text)
            
            # 保存患者-药物映射
            drugs = self.parse_list_cell(row['prescriptions'])
            patient_id = f"{row['subject_id']}_{row['hadm_id']}"
            self.patient_drug_map[patient_id] = drugs
        
        # 编码
        print("编码诊断文本...")
        self.train_embeddings = self.embedding_model.encode_batch(diagnosis_texts)
        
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
        
        # 编码查询
        query_text = " ".join([str(d) for d in query_diagnoses])
        query_embedding = self.embedding_model.encode(query_text)
        
        # 计算相似度
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        train_norms = self.train_embeddings / (np.linalg.norm(self.train_embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = np.dot(train_norms, query_norm)
        
        # 获取 top-k
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        similar_patients = []
        for idx in top_indices:
            if similarities[idx] >= self.config.similarity_threshold:
                patient_data = self.train_data.iloc[idx].to_dict()
                patient_data['similarity'] = float(similarities[idx])
                similar_patients.append(patient_data)
        
        return similar_patients
    
    def get_rag_drugs(self, similar_patients: List[Dict]) -> Dict[str, float]:
        """从RAG检索结果中获取药物"""
        drug_scores = defaultdict(float)
        
        for i, patient in enumerate(similar_patients):
            drugs = self.parse_list_cell(patient.get('prescriptions', []))
            similarity = patient.get('similarity', 0.5)
            
            # 越相似的患者，权重越高
            weight = similarity * (1.0 / (i + 1))  # 位置衰减
            
            for drug in drugs:
                drug_norm = self.normalize_drug_name(drug)
                drug_scores[drug_norm] += weight
        
        return dict(drug_scores)
    
    def get_frequency_drugs(self) -> Dict[str, float]:
        """获取频率统计药物"""
        return self.drug_frequency.copy()
    
    def recommend_drugs(self, patient_diagnoses: List[str]) -> Dict:
        """为患者推荐药物（多轮迭代）"""
        
        all_recommendations = []
        round_details = []
        
        for round_num in range(self.config.num_rounds):
            # 1. 因果推理
            causal_drugs = self.causal_graph.get_causal_drugs(patient_diagnoses)
            causal_drugs = self.causal_graph.adjust_for_synergies(causal_drugs)
            
            # 2. RAG检索
            similar_patients = self.retrieve_similar_patients(patient_diagnoses)
            rag_drugs = self.get_rag_drugs(similar_patients)
            
            # 3. 频率统计
            frequency_drugs = self.get_frequency_drugs()
            
            # 4. 融合生成
            round_recommendations = self.generator.generate_recommendations(
                patient_diagnoses, causal_drugs, rag_drugs, frequency_drugs
            )
            
            # 5. 多轮扩展：基于当前推荐扩展诊断
            if round_num > 0 and round_recommendations:
                # 将上一轮的推荐药物加入查询（模拟临床推理）
                expanded_diagnoses = patient_diagnoses + [f"medication_{d}" for d in round_recommendations[:3]]
                similar_patients_expanded = self.retrieve_similar_patients(expanded_diagnoses, top_k=5)
                rag_drugs_expanded = self.get_rag_drugs(similar_patients_expanded)
                
                # 合并
                for drug, score in rag_drugs_expanded.items():
                    if drug not in rag_drugs:
                        rag_drugs[drug] = score * 0.5
            
            round_details.append({
                'round': round_num + 1,
                'causal_drugs_count': len(causal_drugs),
                'rag_drugs_count': len(rag_drugs),
                'recommendations': round_recommendations
            })
            
            all_recommendations = round_recommendations
        
        # 验证
        verification = self._verify_prescription(all_recommendations)
        
        return {
            'recommendations': all_recommendations,
            'round_details': round_details,
            'verification': verification,
            'method': 'causal_rag_fusion'
        }
    
    def _verify_prescription(self, drug_list: List[str]) -> Dict:
        """验证处方合理性"""
        warnings = []
        drug_lower = [d.lower() for d in drug_list]
        
        # 检查重复用药
        drug_counts = Counter(drug_lower)
        for drug, count in drug_counts.items():
            if count > 1:
                warnings.append({'type': 'duplicate', 'drug': drug})
        
        # 计算合理性分数
        score = 1.0 - len(warnings) * 0.1
        
        return {
            'warnings': warnings,
            'rationality_score': max(0, score)
        }
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估模型性能"""
        print("开始融合系统评估...")
        
        all_f1 = []
        all_precision = []
        all_recall = []
        all_rationality = []
        
        results = []
        
        for idx, row in test_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            ground_truth = self.parse_list_cell(row['prescriptions'])
            
            if not ground_truth:
                continue
            
            # 推荐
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
            all_rationality.append(recommendation_result['verification']['rationality_score'])
            
            results.append({
                'subject_id': row['subject_id'],
                'hadm_id': row['hadm_id'],
                'diagnoses': diagnoses,
                'ground_truth': ground_truth,
                'predicted': predicted,
                'f1': f1,
                'precision': precision,
                'recall': recall,
                'tp': tp,
                'fp': fp,
                'fn': fn
            })
        
        summary = {
            'num_samples': len(results),
            'macro_f1': round(np.mean(all_f1), 4) if all_f1 else 0,
            'macro_precision': round(np.mean(all_precision), 4) if all_precision else 0,
            'macro_recall': round(np.mean(all_recall), 4) if all_recall else 0,
            'avg_rationality': round(np.mean(all_rationality), 4) if all_rationality else 0,
            'results': results
        }
        
        return summary

def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description="Causal RAG Fusion System")
    parser.add_argument("--train_data", type=str, default="real_data_sample/mimic_train.csv")
    parser.add_argument("--test_data", type=str, default="real_data_sample/mimic_test.csv")
    parser.add_argument("--output_file", type=str, default="results/causal_rag_fusion_results.json")
    args = parser.parse_args()
    
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    # 加载数据
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data)} 条记录")
    print(f"测试数据: {len(test_data)} 条记录")
    
    # 创建配置
    config = CausalRAGFusionConfig(
        causal_weight=0.4,
        rag_weight=0.4,
        frequency_weight=0.2,
        retrieval_top_k=15,
        similarity_threshold=0.25,
        num_rounds=3,
        max_recommendations=15,
        min_confidence=0.05
    )
    
    # 创建系统
    system = CausalRAGFusionSystem(config)
    
    # 构建索引
    system.build_index(train_data)
    
    # 评估
    results = system.evaluate(test_data)
    
    # 保存结果
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n融合系统评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"平均合理性: {results['avg_rationality']:.4f}")
    print(f"\nPACE-RAG (MIMIC-IV) F1: 0.4722")
    print(f"差距: {0.4722 - results['macro_f1']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()