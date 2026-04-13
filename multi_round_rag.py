#!/usr/bin/env python3
"""
多轮检索和生成 RAG 药物推荐系统
类似 PACE-RAG 的完整流程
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

@dataclass
class MultiRoundRAGConfig:
    """多轮 RAG 配置"""
    # 检索配置
    retrieval_top_k: int = 7
    similarity_threshold: float = 0.5
    embedding_dim: int = 768
    
    # 多轮配置
    num_rounds: int = 3  # 检索轮数
    refinement_rounds: int = 2  # 细化轮数
    
    # 验证配置
    enable_verifier: bool = True
    verifier_threshold: float = 0.3
    
    # 生成配置
    max_drugs_per_round: int = 5
    min_confidence: float = 0.2
    
    random_seed: int = 42

class TextEmbeddingModel:
    """改进的文本嵌入模型"""
    
    def __init__(self, embedding_dim: int = 768):
        self.embedding_dim = embedding_dim
        np.random.seed(42)
        self.embedding_cache = {}
        
        # 预定义的医学概念嵌入
        self.medical_concepts = self._create_medical_concept_embeddings()
    
    def _create_medical_concept_embeddings(self) -> Dict[str, np.ndarray]:
        """创建医学概念嵌入"""
        concepts = {}
        
        # 疾病概念
        diseases = [
            'hypertension', 'diabetes', 'heart_failure', 'copd', 
            'kidney_disease', 'dementia', 'back_pain', 'gerd',
            'hyperlipidemia', 'atherosclerotic', 'parkinsons', 'stroke'
        ]
        
        # 药物类别
        drug_classes = [
            'ace_inhibitor', 'arb', 'beta_blocker', 'calcium_channel_blocker',
            'diuretic', 'statin', 'ppi', 'ssri', 'nsaid', 'opioid'
        ]
        
        # 为每个概念创建嵌入
        for i, concept in enumerate(diseases + drug_classes):
            # 使用确定性随机嵌入
            np.random.seed(hash(concept) % (2**32))
            embedding = np.random.randn(self.embedding_dim)
            concepts[concept] = embedding / np.linalg.norm(embedding)
        
        return concepts
    
    def extract_medical_concepts(self, text: str) -> List[str]:
        """从文本中提取医学概念"""
        concepts = []
        text_lower = text.lower()
        
        # 疾病关键词映射
        disease_mapping = {
            'hypertension': ['hypertension', 'high blood pressure', 'htn'],
            'diabetes': ['diabetes', 'type 2 diabetes', 'type 1 diabetes', 'dm'],
            'heart_failure': ['heart failure', 'chf', 'congestive heart failure'],
            'copd': ['copd', 'chronic obstructive pulmonary disease'],
            'kidney_disease': ['kidney disease', 'ckd', 'chronic kidney disease'],
            'dementia': ['dementia', 'alzheimer', 'cognitive impairment'],
            'back_pain': ['back pain', 'low back pain', 'lumbar pain'],
            'gerd': ['gerd', 'reflux', 'gastroesophageal reflux'],
            'hyperlipidemia': ['hyperlipidemia', 'high cholesterol', 'dyslipidemia'],
            'atherosclerotic': ['atherosclerotic', 'coronary artery disease', 'cad'],
            'parkinsons': ['parkinson', 'parkinsons disease'],
            'stroke': ['stroke', 'cva', 'cerebrovascular accident']
        }
        
        for concept, keywords in disease_mapping.items():
            for keyword in keywords:
                if keyword in text_lower:
                    concepts.append(concept)
                    break
        
        return list(set(concepts))
    
    def encode(self, text: str) -> np.ndarray:
        """将文本编码为嵌入向量"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        # 提取医学概念
        concepts = self.extract_medical_concepts(text)
        
        if concepts:
            # 使用医学概念嵌入的平均
            concept_embeddings = [self.medical_concepts[c] for c in concepts if c in self.medical_concepts]
            if concept_embeddings:
                embedding = np.mean(concept_embeddings, axis=0)
                embedding = embedding / np.linalg.norm(embedding)
            else:
                embedding = self._encode_general_text(text)
        else:
            embedding = self._encode_general_text(text)
        
        self.embedding_cache[text] = embedding
        return embedding
    
    def _encode_general_text(self, text: str) -> np.ndarray:
        """编码普通文本"""
        # 简单的词袋嵌入
        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return np.zeros(self.embedding_dim)
        
        # 为每个词创建嵌入并平均
        embeddings = []
        for word in words:
            np.random.seed(hash(word) % (2**32))
            word_emb = np.random.randn(self.embedding_dim)
            word_emb = word_emb / np.linalg.norm(word_emb)
            embeddings.append(word_emb)
        
        embedding = np.mean(embeddings, axis=0)
        return embedding / np.linalg.norm(embedding)
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """批量编码"""
        return np.array([self.encode(text) for text in texts])

class DrugInteractionVerifier:
    """药物相互作用验证器（类似 PACE-RAG 的 Delta Verifier）"""
    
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
        
        # 检查类别相互作用
        drug_classes_present = []
        for drug in drug_lower:
            drug_class = self.get_drug_class(drug)
            if drug_class and drug_class not in drug_classes_present:
                drug_classes_present.append(drug_class)
        
        # 检查类别间相互作用
        for i, class1 in enumerate(drug_classes_present):
            for class2 in drug_classes_present[i+1:]:
                if (class1, class2) in self.interactions or (class2, class1) in self.interactions:
                    interaction_key = (class1, class2) if (class1, class2) in self.interactions else (class2, class1)
                    interaction = self.interactions[interaction_key]
                    warnings.append({
                        'type': 'class_interaction',
                        'classes': [class1, class2],
                        'severity': interaction['severity'],
                        'effect': interaction['effect'],
                        'suggestion': f"Monitor for {interaction['effect']}"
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
            # 根据警告严重程度扣分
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
            'is_rational': score >= 0.7  # 合理性阈值
        }

class MultiRoundRAGDrugRecommender:
    """多轮检索和生成 RAG 药物推荐系统"""
    
    def __init__(self, config: MultiRoundRAGConfig):
        self.config = config
        self.embedding_model = TextEmbeddingModel(config.embedding_dim)
        self.verifier = DrugInteractionVerifier()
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
        """构建检索索引"""
        print("构建多轮 RAG 索引...")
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
    
    def retrieve_similar_patients(self, query_text: str, top_k: int = None, 
                                 exclude_indices: List[int] = None) -> List[Dict]:
        """检索相似患者"""
        if top_k is None:
            top_k = self.config.retrieval_top_k
        
        # 编码查询
        query_embedding = self.embedding_model.encode(query_text)
        
        # 计算相似度
        similarities = np.dot(self.train_embeddings, query_embedding)
        
        # 排除已检索的索引
        if exclude_indices:
            for idx in exclude_indices:
                if idx < len(similarities):
                    similarities[idx] = -1  # 设置为最低相似度
        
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
    
    def extract_clinical_focus(self, diagnoses: List[str]) -> Dict:
        """提取临床焦点（类似 PACE-RAG 的 focus keywords）"""
        focus = {
            'diseases': [],
            'symptoms': [],
            'risk_factors': []
        }
        
        # 疾病关键词
        disease_keywords = {
            'hypertension': ['hypertension', 'high blood pressure', 'htn'],
            'diabetes': ['diabetes', 'type 2 diabetes', 'type 1 diabetes'],
            'heart_failure': ['heart failure', 'chf', 'congestive heart failure'],
            'copd': ['copd', 'chronic obstructive pulmonary disease'],
            'kidney_disease': ['kidney disease', 'ckd', 'chronic kidney disease'],
            'dementia': ['dementia', 'alzheimer', 'cognitive impairment'],
            'back_pain': ['back pain', 'low back pain'],
            'gerd': ['gerd', 'reflux', 'gastroesophageal reflux'],
            'hyperlipidemia': ['hyperlipidemia', 'high cholesterol'],
            'atherosclerotic': ['atherosclerotic', 'coronary artery disease']
        }
        
        for diag in diagnoses:
            diag_lower = diag.lower()
            for disease, keywords in disease_keywords.items():
                for keyword in keywords:
                    if keyword in diag_lower:
                        if disease not in focus['diseases']:
                            focus['diseases'].append(disease)
                        break
        
        return focus
    
    def analyze_treatment_patterns_by_focus(self, similar_patients: List[Dict], 
                                          clinical_focus: Dict) -> Dict:
        """按临床焦点分析治疗模式"""
        # 按疾病分组分析
        disease_drug_patterns = {}
        
        for disease in clinical_focus['diseases']:
            disease_drug_patterns[disease] = {
                'drug_counts': {},
                'patient_count': 0
            }
        
        # 分析每个相似患者的治疗模式
        for patient in similar_patients:
            patient_diagnoses = self.parse_list_cell(patient.get('diagnoses', []))
            patient_drugs = self.parse_list_cell(patient.get('prescriptions', []))
            
            # 检查患者有哪些疾病
            patient_diseases = []
            for diag in patient_diagnoses:
                diag_lower = diag.lower()
                for disease in clinical_focus['diseases']:
                    disease_keywords = {
                        'hypertension': ['hypertension', 'high blood pressure'],
                        'diabetes': ['diabetes', 'type 2 diabetes'],
                        'heart_failure': ['heart failure', 'chf'],
                        'copd': ['copd', 'chronic obstructive'],
                        'kidney_disease': ['kidney disease', 'ckd'],
                        'dementia': ['dementia', 'alzheimer'],
                        'back_pain': ['back pain', 'low back pain'],
                        'gerd': ['gerd', 'reflux'],
                        'hyperlipidemia': ['hyperlipidemia', 'high cholesterol'],
                        'atherosclerotic': ['atherosclerotic', 'coronary artery']
                    }
                    
                    if disease in disease_keywords:
                        for keyword in disease_keywords[disease]:
                            if keyword in diag_lower:
                                if disease not in patient_diseases:
                                    patient_diseases.append(disease)
                                break
            
            # 记录每个疾病的药物使用情况
            for disease in patient_diseases:
                if disease in disease_drug_patterns:
                    disease_drug_patterns[disease]['patient_count'] += 1
                    for drug in patient_drugs:
                        drug_norm = self.normalize_drug_name(drug)
                        disease_drug_patterns[disease]['drug_counts'][drug_norm] = \
                            disease_drug_patterns[disease]['drug_counts'].get(drug_norm, 0) + 1
        
        # 计算每个疾病的常见药物
        disease_recommendations = {}
        for disease, pattern in disease_drug_patterns.items():
            if pattern['patient_count'] > 0:
                # 计算药物使用频率
                drug_freq = {drug: count/pattern['patient_count'] 
                           for drug, count in pattern['drug_counts'].items()}
                # 按频率排序
                sorted_drugs = sorted(drug_freq.items(), key=lambda x: x[1], reverse=True)
                disease_recommendations[disease] = {
                    'top_drugs': sorted_drugs[:5],
                    'patient_count': pattern['patient_count']
                }
        
        return disease_recommendations
    
    def generate_initial_recommendation(self, patient_diagnoses: List[str], 
                                      similar_patients: List[Dict]) -> List[str]:
        """生成初始推荐（第一轮）"""
        # 提取临床焦点
        clinical_focus = self.extract_clinical_focus(patient_diagnoses)
        
        # 分析治疗模式
        disease_recommendations = self.analyze_treatment_patterns_by_focus(
            similar_patients, clinical_focus)
        
        # 生成初始推荐
        initial_recommendations = []
        
        # 为每个疾病推荐药物
        for disease, rec_data in disease_recommendations.items():
            for drug, freq in rec_data['top_drugs']:
                if freq >= self.config.min_confidence:
                    drug_norm = self.normalize_drug_name(drug)
                    if drug_norm not in initial_recommendations:
                        initial_recommendations.append(drug_norm)
                if len(initial_recommendations) >= self.config.max_drugs_per_round:
                    break
            if len(initial_recommendations) >= self.config.max_drugs_per_round:
                break
        
        # 如果推荐不足，补充常见药物
        if len(initial_recommendations) < 3:
            sorted_drugs = sorted(self.drug_frequency.items(), 
                                key=lambda x: x[1], reverse=True)
            for drug, _ in sorted_drugs:
                if drug not in initial_recommendations:
                    initial_recommendations.append(drug)
                if len(initial_recommendations) >= 3:
                    break
        
        return initial_recommendations[:self.config.max_drugs_per_round]
    
    def refine_recommendation(self, current_drugs: List[str], 
                            patient_diagnoses: List[str],
                            round_num: int) -> List[str]:
        """细化推荐（后续轮次）"""
        refined_drugs = current_drugs.copy()
        
        # 验证当前推荐
        verification = self.verifier.verify_prescription(refined_drugs)
        
        # 如果有高严重性警告，移除相关药物
        if verification['warnings']:
            for warning in verification['warnings']:
                if warning['severity'] == 'high':
                    if warning['type'] == 'drug_interaction':
                        # 移除相互作用药物中的一个
                        drug1, drug2 = warning['drugs']
                        if drug1 in refined_drugs and drug2 in refined_drugs:
                            # 保留更常见的药物
                            freq1 = self.drug_frequency.get(drug1, 0)
                            freq2 = self.drug_frequency.get(drug2, 0)
                            if freq1 >= freq2:
                                refined_drugs.remove(drug2)
                            else:
                                refined_drugs.remove(drug1)
        
        # 基于临床焦点添加必要药物
        clinical_focus = self.extract_clinical_focus(patient_diagnoses)
        
        # 检查是否覆盖了所有疾病
        covered_diseases = set()
        for drug in refined_drugs:
            # 简单映射：某些药物覆盖某些疾病
            drug_lower = drug.lower()
            if 'lisinopril' in drug_lower or 'amlodipine' in drug_lower:
                covered_diseases.add('hypertension')
            if 'metformin' in drug_lower:
                covered_diseases.add('diabetes')
            if 'furosemide' in drug_lower:
                covered_diseases.add('heart_failure')
            # 可以添加更多映射
        
        # 为未覆盖的疾病添加推荐
        for disease in clinical_focus['diseases']:
            if disease not in covered_diseases:
                # 从训练数据中找到该疾病的常见药物
                for patient_id, drugs in self.patient_drug_map.items():
                    # 这里简化处理：添加常见药物
                    if disease == 'hypertension' and 'lisinopril' not in refined_drugs:
                        refined_drugs.append('lisinopril')
                    elif disease == 'diabetes' and 'metformin' not in refined_drugs:
                        refined_drugs.append('metformin')
                    elif disease == 'heart_failure' and 'furosemide' not in refined_drugs:
                        refined_drugs.append('furosemide')
                    break
        
        # 限制药物数量
        return refined_drugs[:self.config.max_drugs_per_round]
    
    def recommend_drugs(self, patient_diagnoses: List[str]) -> Dict:
        """多轮检索和生成推荐"""
        print(f"开始多轮推荐，诊断: {patient_diagnoses}")
        
        all_recommendations = []
        retrieval_history = []
        excluded_indices = []
        
        # 多轮检索
        for round_num in range(self.config.num_rounds):
            print(f"\n--- 第 {round_num + 1} 轮检索 ---")
            
            # 构建查询文本
            if round_num == 0:
                query_text = " ".join(patient_diagnoses)
            else:
                # 后续轮次：结合诊断和当前推荐
                current_drugs = all_recommendations[-1] if all_recommendations else []
                query_text = " ".join(patient_diagnoses + current_drugs)
            
            # 检索相似患者
            similar_patients = self.retrieve_similar_patients(
                query_text, 
                top_k=self.config.retrieval_top_k,
                exclude_indices=excluded_indices
            )
            
            # 记录检索历史
            round_info = {
                'round': round_num + 1,
                'query': query_text,
                'num_retrieved': len(similar_patients),
                'similar_patients': [p.get('index') for p in similar_patients]
            }
            retrieval_history.append(round_info)
            
            # 更新排除索引
            for patient in similar_patients:
                if 'index' in patient:
                    excluded_indices.append(patient['index'])
            
            # 生成推荐
            if round_num == 0:
                # 第一轮：初始推荐
                recommendations = self.generate_initial_recommendation(
                    patient_diagnoses, similar_patients)
            else:
                # 后续轮次：细化推荐
                recommendations = self.refine_recommendation(
                    all_recommendations[-1], patient_diagnoses, round_num)
            
            all_recommendations.append(recommendations)
            print(f"第 {round_num + 1} 轮推荐: {recommendations}")
        
        # 最终验证
        final_recommendations = all_recommendations[-1] if all_recommendations else []
        if self.config.enable_verifier:
            final_verification = self.verifier.verify_prescription(final_recommendations)
            print(f"\n最终验证: 合理性分数 = {final_verification['rationality_score']:.2f}")
            if final_verification['warnings']:
                print("警告:")
                for warning in final_verification['warnings']:
                    print(f"  - {warning['type']}: {warning.get('effect', 'N/A')}")
        
        return {
            'final_recommendations': final_recommendations,
            'all_recommendations': all_recommendations,
            'retrieval_history': retrieval_history,
            'verification': final_verification if self.config.enable_verifier else None
        }
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估模型性能"""
        print("开始多轮 RAG 评估...")
        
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
            
            # 多轮推荐
            recommendation_result = self.recommend_drugs(diagnoses)
            predicted = recommendation_result['final_recommendations']
            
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
            if recommendation_result['verification']:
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
                'recommendation_history': recommendation_result['all_recommendations'],
                'retrieval_history': recommendation_result['retrieval_history']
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
    parser = argparse.ArgumentParser(description="Multi-round RAG Drug Recommendation System")
    parser.add_argument("--train_data", type=str, default="data/mimic_train.csv", help="训练数据路径")
    parser.add_argument("--test_data", type=str, default="data/mimic_test.csv", help="测试数据路径")
    parser.add_argument("--output_file", type=str, default="results/multi_round_rag_results.json", help="输出文件路径")
    parser.add_argument("--num_rounds", type=int, default=3, help="检索轮数")
    parser.add_argument("--retrieval_top_k", type=int, default=7, help="每轮检索数量")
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
    config = MultiRoundRAGConfig(
        num_rounds=args.num_rounds,
        retrieval_top_k=args.retrieval_top_k,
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
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n多轮 RAG 评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"平均合理性分数: {results['avg_rationality_score']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()