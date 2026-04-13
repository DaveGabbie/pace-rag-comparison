#!/usr/bin/env python3
"""
离线 LLM 集成 RAG 药物推荐系统
不依赖在线模型下载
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
class OfflineLLMRAGConfig:
    """离线 LLM RAG 配置"""
    # 嵌入配置
    embedding_dim: int = 384
    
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

class OfflineEmbeddingModel:
    """离线嵌入模型（使用缓存的嵌入）"""
    
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.embedding_cache = {}
        
        # 预定义的医学概念嵌入
        self.medical_concepts = self._create_medical_concept_embeddings()
    
    def _create_medical_concept_embeddings(self) -> Dict[str, np.ndarray]:
        """创建医学概念嵌入"""
        concepts = {}
        
        # 疾病类别
        disease_categories = [
            'cardiovascular', 'endocrine', 'respiratory', 'gastrointestinal',
            'genitourinary', 'neoplasm', 'mental', 'neurological', 'musculoskeletal',
            'hematological', 'infectious', 'dermatological', 'ophthalmological',
            'otological', 'oral', 'pregnancy', 'congenital', 'symptoms',
            'injury', 'external_causes'
        ]
        
        for i, category in enumerate(disease_categories):
            np.random.seed(hash(category) % (2**32))
            embedding = np.random.randn(self.embedding_dim)
            concepts[category] = embedding / np.linalg.norm(embedding)
        
        return concepts
    
    def encode(self, text: str) -> np.ndarray:
        """将文本编码为嵌入向量"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        # 分析文本中的医学概念
        concepts = self._extract_medical_concepts(text)
        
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
    
    def _extract_medical_concepts(self, text: str) -> List[str]:
        """从文本中提取医学概念"""
        concepts = []
        text_lower = text.lower()
        
        # 检查疾病类别
        category_mapping = {
            'cardiovascular': ['i', 'heart', 'cardiovascular', 'hypertension', 'coronary'],
            'endocrine': ['e', 'diabetes', 'thyroid', 'adrenal', 'pituitary'],
            'respiratory': ['j', 'copd', 'asthma', 'pneumonia', 'bronchitis'],
            'gastrointestinal': ['k', 'gastritis', 'ulcer', 'colitis', 'hepatitis'],
            'genitourinary': ['n', 'kidney', 'renal', 'urinary', 'bladder'],
            'neoplasm': ['c', 'cancer', 'tumor', 'carcinoma', 'lymphoma'],
            'mental': ['f', 'depression', 'anxiety', 'schizophrenia', 'bipolar'],
            'neurological': ['g', 'stroke', 'epilepsy', 'parkinson', 'alzheimer'],
            'musculoskeletal': ['m', 'arthritis', 'osteoporosis', 'fracture', 'back pain'],
            'hematological': ['d', 'anemia', 'leukemia', 'lymphoma', 'coagulation'],
            'infectious': ['b', 'infection', 'sepsis', 'pneumonia', 'uti'],
            'dermatological': ['l', 'rash', 'dermatitis', 'psoriasis', 'eczema'],
            'ophthalmological': ['h', 'glaucoma', 'cataract', 'retinopathy'],
            'otological': ['h', 'hearing', 'vertigo', 'tinnitus'],
            'oral': ['k', 'dental', 'gingivitis', 'caries'],
            'pregnancy': ['o', 'pregnancy', 'obstetric', 'prenatal'],
            'congenital': ['q', 'congenital', 'malformation', 'genetic'],
            'symptoms': ['r', 'pain', 'fever', 'nausea', 'vomiting'],
            'injury': ['s', 'fracture', 'injury', 'trauma', 'wound'],
            'external_causes': ['v', 'accident', 'fall', 'poisoning']
        }
        
        for category, keywords in category_mapping.items():
            for keyword in keywords:
                if keyword in text_lower:
                    concepts.append(category)
                    break
        
        return list(set(concepts))
    
    def _encode_general_text(self, text: str) -> np.ndarray:
        """编码普通文本"""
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

class OfflineLLMGenerator:
    """离线 LLM 生成器（基于规则和模板）"""
    
    def __init__(self):
        # 常见疾病-药物映射
        self.disease_drug_map = {
            'cardiovascular': {
                'hypertension': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol'],
                'heart_failure': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'digoxin'],
                'coronary_artery_disease': ['aspirin', 'atorvastatin', 'clopidogrel', 'metoprolol', 'nitroglycerin'],
                'atrial_fibrillation': ['warfarin', 'apixaban', 'metoprolol', 'diltiazem', 'amiodarone'],
                'default': ['aspirin', 'atorvastatin', 'lisinopril', 'metoprolol']
            },
            'endocrine': {
                'diabetes_type2': ['metformin', 'glipizide', 'sitagliptin', 'insulin', 'empagliflozin'],
                'diabetes_type1': ['insulin', 'glucagon'],
                'hypothyroidism': ['levothyroxine'],
                'hyperthyroidism': ['methimazole', 'propylthiouracil'],
                'default': ['metformin', 'insulin', 'levothyroxine']
            },
            'respiratory': {
                'copd': ['albuterol', 'tiotropium', 'fluticasone', 'salmeterol', 'prednisone'],
                'asthma': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol'],
                'pneumonia': ['amoxicillin', 'azithromycin', 'levofloxacin', 'ceftriaxone'],
                'default': ['albuterol', 'prednisone', 'azithromycin']
            },
            'gastrointestinal': {
                'gerd': ['omeprazole', 'pantoprazole', 'famotidine', 'esomeprazole'],
                'peptic_ulcer': ['omeprazole', 'amoxicillin', 'clarithromycin', 'metronidazole'],
                'inflammatory_bowel_disease': ['mesalamine', 'prednisone', 'azathioprine', 'infliximab'],
                'default': ['omeprazole', 'ondansetron', 'docusate']
            },
            'mental': {
                'depression': ['sertraline', 'fluoxetine', 'escitalopram', 'venlafaxine', 'bupropion'],
                'anxiety': ['lorazepam', 'alprazolam', 'sertraline', 'buspirone'],
                'bipolar': ['lithium', 'valproate', 'lamotrigine', 'quetiapine'],
                'schizophrenia': ['risperidone', 'olanzapine', 'haloperidol', 'aripiprazole'],
                'default': ['sertraline', 'escitalopram', 'trazodone']
            },
            'neurological': {
                'stroke': ['aspirin', 'clopidogrel', 'atorvastatin', 'lisinopril'],
                'epilepsy': ['levetiracetam', 'lamotrigine', 'valproate', 'carbamazepine'],
                'parkinsons': ['levodopa', 'carbidopa', 'pramipexole', 'ropinirole'],
                'alzheimers': ['donepezil', 'memantine', 'rivastigmine'],
                'default': ['gabapentin', 'levetiracetam', 'baclofen']
            },
            'musculoskeletal': {
                'osteoarthritis': ['acetaminophen', 'ibuprofen', 'naproxen', 'celecoxib'],
                'rheumatoid_arthritis': ['methotrexate', 'hydroxychloroquine', 'prednisone', 'adalimumab'],
                'osteoporosis': ['alendronate', 'calcium', 'vitamin_d', 'zoledronic_acid'],
                'default': ['acetaminophen', 'ibuprofen', 'cyclobenzaprine']
            }
        }
        
        # 常见药物（用于默认推荐）
        self.common_drugs = [
            'acetaminophen', 'aspirin', 'atorvastatin', 'lisinopril', 'metformin',
            'omeprazole', 'levothyroxine', 'amlodipine', 'metoprolol', 'losartan',
            'gabapentin', 'hydrochlorothiazide', 'sertraline', 'furosemide', 'pantoprazole',
            'warfarin', 'prednisone', 'tramadol', 'escitalopram', 'insulin'
        ]
    
    def generate_recommendations(self, patient_diagnoses: List[str], 
                               similar_cases: List[Dict],
                               drug_patterns: Dict) -> List[str]:
        """生成个性化推荐"""
        recommendations = []
        
        # 1. 基于诊断的推荐
        for diag in patient_diagnoses:
            diag_str = str(diag).lower()
            
            # 确定疾病类别
            category = self._determine_disease_category(diag_str)
            
            if category in self.disease_drug_map:
                # 获取该类别的药物映射
                category_drugs = self.disease_drug_map[category]
                
                # 尝试匹配具体疾病
                for disease, drugs in category_drugs.items():
                    if disease != 'default' and disease in diag_str:
                        recommendations.extend(drugs)
                        break
                else:
                    # 使用默认药物
                    if 'default' in category_drugs:
                        recommendations.extend(category_drugs['default'])
        
        # 2. 从药物模式中补充
        if drug_patterns and 'top_drugs' in drug_patterns:
            for drug, freq in drug_patterns['top_drugs']:
                if freq >= 0.2:  # 至少 20% 的相似患者使用
                    if drug not in recommendations:
                        recommendations.append(drug)
        
        # 3. 从相似病例中补充
        if len(recommendations) < 5:
            for case in similar_cases[:3]:
                drugs = case.get('prescriptions', [])
                if isinstance(drugs, str):
                    try:
                        drugs = ast.literal_eval(drugs)
                    except:
                        drugs = []
                
                for drug in drugs:
                    if drug not in recommendations:
                        recommendations.append(drug)
                    if len(recommendations) >= 10:
                        break
                if len(recommendations) >= 10:
                    break
        
        # 4. 如果仍然不足，补充常见药物
        if len(recommendations) < 5:
            for drug in self.common_drugs:
                if drug not in recommendations:
                    recommendations.append(drug)
                if len(recommendations) >= 10:
                    break
        
        # 去重并限制数量
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            rec_lower = rec.lower()
            if rec_lower not in seen:
                seen.add(rec_lower)
                unique_recommendations.append(rec)
        
        return unique_recommendations[:10]
    
    def _determine_disease_category(self, diagnosis: str) -> str:
        """确定疾病类别"""
        # ICD-10 代码前缀映射
        icd_prefix_map = {
            'i': 'cardiovascular',
            'e': 'endocrine',
            'j': 'respiratory',
            'k': 'gastrointestinal',
            'n': 'genitourinary',
            'c': 'neoplasm',
            'f': 'mental',
            'g': 'neurological',
            'm': 'musculoskeletal',
            'd': 'hematological',
            'b': 'infectious',
            'l': 'dermatological',
            'h': 'ophthalmological',
            'o': 'pregnancy',
            'q': 'congenital',
            'r': 'symptoms',
            's': 'injury',
            'v': 'external_causes'
        }
        
        # 检查 ICD-10 代码前缀
        if diagnosis and len(diagnosis) > 0:
            first_char = diagnosis[0].lower()
            if first_char in icd_prefix_map:
                return icd_prefix_map[first_char]
        
        # 关键词匹配
        keywords_map = {
            'cardiovascular': ['heart', 'cardiac', 'hypertension', 'coronary', 'angina'],
            'endocrine': ['diabetes', 'thyroid', 'adrenal', 'pituitary', 'metabolic'],
            'respiratory': ['lung', 'pulmonary', 'copd', 'asthma', 'pneumonia'],
            'gastrointestinal': ['stomach', 'intestine', 'liver', 'pancreas', 'gallbladder'],
            'genitourinary': ['kidney', 'renal', 'urinary', 'bladder', 'prostate'],
            'neoplasm': ['cancer', 'tumor', 'carcinoma', 'lymphoma', 'leukemia'],
            'mental': ['depression', 'anxiety', 'schizophrenia', 'bipolar', 'psychiatric'],
            'neurological': ['brain', 'nerve', 'stroke', 'epilepsy', 'parkinson'],
            'musculoskeletal': ['bone', 'joint', 'muscle', 'arthritis', 'fracture']
        }
        
        for category, keywords in keywords_map.items():
            for keyword in keywords:
                if keyword in diagnosis:
                    return category
        
        return 'default'

class DrugInteractionVerifier:
    """药物相互作用验证器"""
    
    def __init__(self):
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
    
    def verify_prescription(self, drug_list: List[str]) -> Dict:
        """验证处方合理性"""
        warnings = []
        drug_lower = [d.lower() for d in drug_list]
        
        # 检查药物相互作用
        for (drug1, drug2), interaction in self.interactions.items():
            if drug1 in drug_lower and drug2 in drug_lower:
                warnings.append({
                    'type': 'drug_interaction',
                    'drugs': [drug1, drug2],
                    'severity': interaction['severity'],
                    'effect': interaction['effect']
                })
        
        # 检查重复用药
        drug_counts = Counter(drug_lower)
        for drug, count in drug_counts.items():
            if count > 1:
                warnings.append({
                    'type': 'duplicate_drug',
                    'drug': drug,
                    'count': count
                })
        
        # 计算合理性分数
        if not warnings:
            score = 1.0
        else:
            penalty = sum(0.3 if w['severity'] == 'high' else 0.2 for w in warnings)
            score = max(0, 1.0 - penalty)
        
        return {
            'warnings': warnings,
            'rationality_score': score,
            'is_rational': score >= 0.7
        }

class OfflineLLMRAGDrugRecommender:
    """离线 LLM 集成 RAG 药物推荐系统"""
    
    def __init__(self, config: OfflineLLMRAGConfig):
        self.config = config
        self.embedding_model = OfflineEmbeddingModel(config.embedding_dim)
        self.llm_generator = OfflineLLMGenerator()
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
    
    def prepare_text_for_embedding(self, diagnoses: List[str]) -> str:
        """准备用于嵌入的文本"""
        diagnosis_texts = []
        for diag in diagnoses:
            diag_str = str(diag)
            if diag_str.startswith('I'):
                diagnosis_texts.append(f"cardiovascular {diag_str}")
            elif diag_str.startswith('E'):
                diagnosis_texts.append(f"endocrine {diag_str}")
            elif diag_str.startswith('J'):
                diagnosis_texts.append(f"respiratory {diag_str}")
            elif diag_str.startswith('K'):
                diagnosis_texts.append(f"gastrointestinal {diag_str}")
            elif diag_str.startswith('N'):
                diagnosis_texts.append(f"genitourinary {diag_str}")
            elif diag_str.startswith('C'):
                diagnosis_texts.append(f"neoplasm {diag_str}")
            elif diag_str.startswith('F'):
                diagnosis_texts.append(f"mental {diag_str}")
            elif diag_str.startswith('G'):
                diagnosis_texts.append(f"neurological {diag_str}")
            elif diag_str.startswith('M'):
                diagnosis_texts.append(f"musculoskeletal {diag_str}")
            else:
                diagnosis_texts.append(f"condition {diag_str}")
        
        return " ".join(diagnosis_texts)
    
    def build_index(self, train_data: pd.DataFrame):
        """构建检索索引"""
        print("构建离线 LLM RAG 索引...")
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
        
        # 准备查询文本
        query_text = self.prepare_text_for_embedding(query_diagnoses)
        
        # 编码查询
        query_embedding = self.embedding_model.encode(query_text)
        
        # 计算余弦相似度
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        train_norms = self.train_embeddings / np.linalg.norm(self.train_embeddings, axis=1, keepdims=True)
        similarities = np.dot(train_norms, query_norm)
        
        # 获取 top-k 相似患者
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        similar_patients = []
        for idx in top_indices:
            if similarities[idx] >= self.config.similarity_threshold:
                patient_data = self.train_data.iloc[idx].to_dict()
                patient_data['similarity'] = float(similarities[idx])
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
        
        drug_frequencies = {drug: count/total_patients for drug, count in drug_counts.items()}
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
        
        # 3. 使用离线 LLM 生成个性化推荐
        llm_recommendations = self.llm_generator.generate_recommendations(
            patient_diagnoses, similar_patients, drug_patterns
        )
        
        # 4. 验证推荐
        if self.config.enable_verifier:
            verification = self.verifier.verify_prescription(llm_recommendations)
        else:
            verification = {'rationality_score': 1.0, 'warnings': []}
        
        return {
            'recommendations': llm_recommendations,
            'similar_patients': [i for i in range(min(5, len(similar_patients)))],
            'drug_patterns': drug_patterns,
            'verification': verification,
            'method': 'offline_llm_integrated'
        }
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估模型性能"""
        print("开始离线 LLM RAG 评估...")
        
        all_f1 = []
        all_precision = []
        all_recall = []
        all_rationality_scores = []
        
        results = []
        
        for idx, row in test_data.iterrows():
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
    parser = argparse.ArgumentParser(description="Offline LLM Integrated RAG Drug Recommendation System")
    parser.add_argument("--train_data", type=str, default="real_data_sample/mimic_train.csv", help="训练数据路径")
    parser.add_argument("--test_data", type=str, default="real_data_sample/mimic_test.csv", help="测试数据路径")
    parser.add_argument("--output_file", type=str, default="results/offline_llm_rag_results.json", help="输出文件路径")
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
    config = OfflineLLMRAGConfig(
        retrieval_top_k=10,
        enable_verifier=True,
        random_seed=42
    )
    
    # 创建推荐系统
    recommender = OfflineLLMRAGDrugRecommender(config)
    
    # 构建索引
    recommender.build_index(train_data)
    
    # 评估
    results = recommender.evaluate(test_data)
    
    # 保存结果
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n离线 LLM RAG 评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"平均合理性分数: {results['avg_rationality_score']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()