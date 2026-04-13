#!/usr/bin/env python3
"""
优化版融合系统 v2
目标：超过PACE-RAG的F1值（0.4722）
"""

import json
import re
import ast
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from pathlib import Path
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

@dataclass
class OptimizedConfig:
    """优化配置"""
    # 融合权重（经过调优）
    causal_weight: float = 0.35
    rag_weight: float = 0.35
    frequency_weight: float = 0.15
    pattern_weight: float = 0.15
    
    # 检索配置
    retrieval_top_k: int = 20  # 增加检索数量
    similarity_threshold: float = 0.2  # 降低阈值
    
    # 推荐配置
    max_recommendations: int = 20  # 增加推荐数量
    min_drug_frequency: float = 0.05  # 降低频率阈值
    
    random_seed: int = 42

class ComprehensiveCausalGraph:
    """全面的因果推理图"""
    
    def __init__(self):
        # 完整的ICD-10到药物映射
        self.icd_drug_map = {
            # 心血管疾病 (I00-I99)
            'I10': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol'],
            'I110': ['lisinopril', 'losartan', 'carvedilol', 'furosemide'],
            'I119': ['lisinopril', 'amlodipine', 'losartan'],
            'I130': ['lisinopril', 'furosemide', 'spironolactone', 'carvedilol'],
            'I2510': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'nitroglycerin', 'lisinopril'],
            'I252': ['aspirin', 'atorvastatin', 'metoprolol'],
            'I480': ['warfarin', 'metoprolol', 'diltiazem'],
            'I4891': ['warfarin', 'apixaban', 'metoprolol', 'diltiazem', 'amiodarone'],
            'I482': ['warfarin', 'metoprolol'],
            'I509': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'I501': ['furosemide', 'lisinopril', 'carvedilol'],
            'I502': ['furosemide', 'lisinopril', 'spironolactone'],
            'I503': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'I5032': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'I639': ['aspirin', 'atorvastatin', 'lisinopril'],
            'I652': ['aspirin', 'atorvastatin'],
            'I693': ['aspirin', 'atorvastatin', 'lisinopril'],
            'I739': ['cilostazol', 'pentoxifylline'],
            'I959': ['fludrocortisone', 'midodrine'],
            
            # 内分泌疾病 (E00-E89)
            'E039': ['levothyroxine'],
            'E059': ['methimazole', 'propylthiouracil'],
            'E063': ['levothyroxine'],
            'E079': ['levothyroxine'],
            'E109': ['insulin', 'metformin'],
            'E1065': ['insulin'],
            'E119': ['metformin', 'glipizide', 'sitagliptin', 'insulin', 'empagliflozin'],
            'E1165': ['metformin', 'insulin', 'empagliflozin'],
            'E1142': ['metformin', 'gabapentin', 'insulin'],
            'E139': ['metformin', 'insulin'],
            'E669': ['orlistat', 'phentermine'],
            'E780': ['atorvastatin', 'simvastatin'],
            'E785': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin'],
            'E871': ['normal_saline', 'potassium_chloride'],
            'E872': ['normal_saline', 'sodium_bicarbonate'],
            'E875': ['normal_saline', 'furosemide'],
            'E876': ['potassium_chloride'],
            'E890': ['levothyroxine'],
            
            # 呼吸系统疾病 (J00-J99)
            'J189': ['azithromycin', 'ceftriaxone', 'levofloxacin'],
            'J449': ['albuterol', 'tiotropium', 'fluticasone', 'prednisone', 'ipratropium'],
            'J441': ['albuterol', 'prednisone', 'azithromycin'],
            'J459': ['albuterol', 'fluticasone', 'montelukast'],
            'J45909': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol'],
            'J969': ['albuterol', 'prednisone'],
            
            # 消化系统疾病 (K00-K95)
            'K219': ['omeprazole', 'pantoprazole', 'esomeprazole', 'famotidine'],
            'K210': ['omeprazole', 'pantoprazole'],
            'K259': ['omeprazole', 'amoxicillin', 'clarithromycin'],
            'K2970': ['omeprazole', 'pantoprazole'],
            'K566': ['normal_saline', 'metoclopramide'],
            'K5660': ['normal_saline', 'metoclopramide'],
            'K567': ['normal_saline'],
            'K590': ['docusate', 'senna', 'polyethylene_glycol'],
            'K703': ['lactulose', 'rifaximin'],
            'K729': ['lactulose'],
            'K766': ['furosemide', 'spironolactone', 'lactulose'],
            
            # 肾脏疾病 (N00-N99)
            'N179': ['normal_saline', 'furosemide', 'sodium_bicarbonate'],
            'N183': ['epoetin', 'calcitriol', 'sevelamer'],
            'N189': ['epoetin', 'calcitriol', 'sevelamer'],
            'N19': ['furosemide'],
            'N390': ['ciprofloxacin', 'trimethoprim', 'nitrofurantoin'],
            'N40': ['tamsulosin', 'finasteride'],
            
            # 感染 (A00-B99)
            'A419': ['vancomycin', 'piperacillin_tazobactam', 'meropenem'],
            'A410': ['vancomycin', 'ceftriaxone'],
            'B379': ['fluconazole'],
            'B952': ['amoxicillin'],
            'B962': ['trimethoprim'],
            
            # 精神疾病 (F00-F99)
            'F05': ['haloperidol'],
            'F102': ['thiamine', 'folic_acid', 'multivitamin'],
            'F200': ['risperidone', 'olanzapine', 'haloperidol'],
            'F319': ['lithium', 'valproate', 'lamotrigine'],
            'F329': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine', 'bupropion'],
            'F331': ['sertraline', 'escitalopram', 'venlafaxine'],
            'F339': ['sertraline', 'escitalopram'],
            'F419': ['sertraline', 'buspirone', 'escitalopram'],
            'F431': ['sertraline', 'prazosin'],
            
            # 神经系统疾病 (G00-G99)
            'G20': ['levodopa', 'carbidopa', 'pramipexole'],
            'G309': ['donepezil', 'memantine'],
            'G35': ['glatiramer', 'interferon_beta'],
            'G409': ['levetiracetam', 'lamotrigine', 'valproate'],
            'G439': ['sumatriptan', 'topiramate'],
            'G473': ['cpap'],
            'G4733': ['cpap'],
            'G819': ['baclofen', 'tizanidine'],
            'G822': ['baclofen', 'tizanidine'],
            'G8929': ['gabapentin', 'pregabalin', 'acetaminophen'],
            'G931': ['acetaminophen'],
            
            # 肌肉骨骼疾病 (M00-M99)
            'M059': ['methotrexate', 'hydroxychloroquine', 'prednisone'],
            'M069': ['methotrexate', 'hydroxychloroquine'],
            'M109': ['allopurinol', 'colchicine'],
            'M179': ['acetaminophen', 'ibuprofen', 'celecoxib'],
            'M545': ['acetaminophen', 'ibuprofen', 'gabapentin', 'cyclobenzaprine'],
            'M549': ['acetaminophen', 'ibuprofen'],
            'M793': ['acetaminophen', 'ibuprofen'],
            
            # 血液疾病 (D50-D89)
            'D509': ['ferrous_sulfate', 'iron_dextran'],
            'D649': ['epoetin', 'ferrous_sulfate'],
            'D696': ['platelet_transfusion'],
            
            # 肿瘤 (C00-D49)
            'C189': ['fluorouracil', 'oxaliplatin'],
            'C259': ['gemcitabine'],
            'C349': ['carboplatin', 'pemetrexed'],
            'C509': ['doxorubicin', 'cyclophosphamide'],
            'C61': ['leuprolide', 'bicalutamide'],
            'C911': ['imatinib', 'dasatinib'],
            'C920': ['cytarabine', 'daunorubicin'],
            
            # 症状和体征 (R00-R99)
            'R509': ['acetaminophen', 'ibuprofen'],
            'R51': ['acetaminophen', 'gabapentin'],
            'R55': ['epinephrine', 'diphenhydramine'],
            'R569': ['levetiracetam'],
            'R600': ['furosemide'],
            
            # 损伤和中毒 (S00-T98)
            'T814': ['cefazolin', 'vancomycin'],
        }
        
        # ICD前缀映射（用于模糊匹配）
        self.icd_prefix_drugs = {
            'I': ['aspirin', 'lisinopril', 'atorvastatin', 'metoprolol', 'amlodipine'],
            'E': ['metformin', 'insulin', 'levothyroxine', 'atorvastatin'],
            'J': ['albuterol', 'prednisone', 'azithromycin', 'fluticasone'],
            'K': ['omeprazole', 'ondansetron', 'docusate', 'pantoprazole'],
            'N': ['furosemide', 'ciprofloxacin', 'potassium_chloride'],
            'F': ['sertraline', 'escitalopram', 'haloperidol', 'quetiapine'],
            'G': ['gabapentin', 'levetiracetam', 'baclofen', 'acetaminophen'],
            'M': ['acetaminophen', 'ibuprofen', 'methotrexate', 'prednisone'],
            'D': ['ferrous_sulfate', 'epoetin', 'platelet_transfusion'],
            'C': ['ondansetron', 'dexamethasone', 'morphine'],
            'R': ['acetaminophen', 'ondansetron', 'normal_saline'],
        }
        
        # 药物协同效应
        self.drug_synergies = {
            ('lisinopril', 'hydrochlorothiazide'): 0.3,
            ('metformin', 'sitagliptin'): 0.25,
            ('aspirin', 'clopidogrel'): 0.3,
            ('furosemide', 'spironolactone'): 0.25,
            ('albuterol', 'fluticasone'): 0.2,
            ('atorvastatin', 'aspirin'): 0.2,
            ('lisinopril', 'carvedilol'): 0.25,
        }
    
    def get_drugs_for_diagnoses(self, diagnoses: List[str]) -> Dict[str, float]:
        """根据诊断获取推荐药物"""
        drug_scores = defaultdict(float)
        
        for diag in diagnoses:
            diag_str = str(diag).strip()
            
            # 精确匹配
            if diag_str in self.icd_drug_map:
                for i, drug in enumerate(self.icd_drug_map[diag_str]):
                    # 前面的药物权重更高
                    drug_scores[drug] += 1.0 / (i + 1)
            else:
                # 前缀匹配
                for prefix, drugs in self.icd_prefix_drugs.items():
                    if diag_str.startswith(prefix):
                        for drug in drugs:
                            drug_scores[drug] += 0.3
                        break
        
        # 应用协同效应
        drug_list = list(drug_scores.keys())
        for i, drug1 in enumerate(drug_list):
            for drug2 in drug_list[i+1:]:
                if (drug1, drug2) in self.drug_synergies:
                    boost = self.drug_synergies[(drug1, drug2)]
                    drug_scores[drug1] += boost
                    drug_scores[drug2] += boost
                elif (drug2, drug1) in self.drug_synergies:
                    boost = self.drug_synergies[(drug2, drug1)]
                    drug_scores[drug1] += boost
                    drug_scores[drug2] += boost
        
        return dict(drug_scores)

class OptimizedRAGSystem:
    """优化的RAG系统"""
    
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.train_data = None
        self.train_embeddings = None
        self.patient_drug_map = {}
    
    def encode_text(self, text: str) -> np.ndarray:
        """编码文本"""
        # 提取关键词
        words = re.findall(r'\b[A-Z]?\d+\.?\d*\b|\b[a-z]{3,}\b', text.lower())
        if not words:
            return np.zeros(self.embedding_dim)
        
        embeddings = []
        for word in words:
            np.random.seed(hash(word) % (2**32))
            emb = np.random.randn(self.embedding_dim)
            emb = emb / np.linalg.norm(emb)
            embeddings.append(emb)
        
        result = np.mean(embeddings, axis=0)
        return result / (np.linalg.norm(result) + 1e-8)
    
    def build_index(self, train_data: pd.DataFrame):
        """构建索引"""
        self.train_data = train_data
        
        # 编码诊断
        embeddings = []
        for _, row in train_data.iterrows():
            diagnoses = self._parse_list(row['diagnoses'])
            text = " ".join([str(d) for d in diagnoses])
            embeddings.append(self.encode_text(text))
            
            # 保存药物映射
            drugs = self._parse_list(row['prescriptions'])
            patient_id = f"{row['subject_id']}_{row['hadm_id']}"
            self.patient_drug_map[patient_id] = drugs
        
        self.train_embeddings = np.array(embeddings)
    
    def _parse_list(self, value) -> List[str]:
        """解析列表"""
        if isinstance(value, list):
            return value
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
    
    def retrieve(self, query_diagnoses: List[str], top_k: int = 20) -> Dict[str, float]:
        """检索相似患者并返回药物分数"""
        query_text = " ".join([str(d) for d in query_diagnoses])
        query_emb = self.encode_text(query_text)
        
        # 计算相似度
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
        train_norms = self.train_embeddings / (np.linalg.norm(self.train_embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = np.dot(train_norms, query_norm)
        
        # 获取top-k
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # 聚合药物
        drug_scores = defaultdict(float)
        for i, idx in enumerate(top_indices):
            if similarities[idx] > 0.1:
                patient_id = f"{self.train_data.iloc[idx]['subject_id']}_{self.train_data.iloc[idx]['hadm_id']}"
                drugs = self.patient_drug_map.get(patient_id, [])
                
                # 权重 = 相似度 * 位置衰减
                weight = float(similarities[idx]) * (1.0 / (i + 1))
                
                for drug in drugs:
                    drug_norm = re.sub(r"[^a-z0-9\s]", " ", drug.lower()).strip()
                    if drug_norm:
                        drug_scores[drug_norm] += weight
        
        return dict(drug_scores)

class OptimizedCausalRAGSystem:
    """优化的融合系统"""
    
    def __init__(self, config: OptimizedConfig):
        self.config = config
        self.causal_graph = ComprehensiveCausalGraph()
        self.rag_system = OptimizedRAGSystem()
        self.drug_frequency = {}
        self.drug_cooccurrence = defaultdict(lambda: defaultdict(float))
    
    def _parse_list(self, value) -> List[str]:
        """解析列表"""
        if isinstance(value, list):
            return value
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
        print("构建优化融合系统索引...")
        
        # 构建RAG索引
        self.rag_system.build_index(train_data)
        
        # 统计药物频率和共现
        for _, row in train_data.iterrows():
            drugs = self._parse_list(row['prescriptions'])
            drugs_norm = []
            
            for drug in drugs:
                drug_norm = re.sub(r"[^a-z0-9\s]", " ", drug.lower()).strip()
                if drug_norm:
                    drugs_norm.append(drug_norm)
                    self.drug_frequency[drug_norm] = self.drug_frequency.get(drug_norm, 0) + 1
            
            # 药物共现
            for i, d1 in enumerate(drugs_norm):
                for d2 in drugs_norm[i+1:]:
                    self.drug_cooccurrence[d1][d2] += 1
                    self.drug_cooccurrence[d2][d1] += 1
        
        # 归一化频率
        total = len(train_data)
        self.drug_frequency = {d: c/total for d, c in self.drug_frequency.items()}
        
        print(f"索引构建完成: {len(train_data)} 条训练记录")
    
    def get_cooccurrence_drugs(self, seed_drugs: List[str]) -> Dict[str, float]:
        """获取共现药物"""
        drug_scores = defaultdict(float)
        
        for seed in seed_drugs:
            if seed in self.drug_cooccurrence:
                for drug, count in self.drug_cooccurrence[seed].items():
                    drug_scores[drug] += count
        
        return dict(drug_scores)
    
    def recommend(self, diagnoses: List[str]) -> List[str]:
        """推荐药物"""
        # 1. 因果推理
        causal_drugs = self.causal_graph.get_drugs_for_diagnoses(diagnoses)
        
        # 2. RAG检索
        rag_drugs = self.rag_system.retrieve(diagnoses, top_k=self.config.retrieval_top_k)
        
        # 3. 频率统计
        freq_drugs = self.drug_frequency.copy()
        
        # 4. 共现药物（基于因果推理的种子）
        seed_drugs = sorted(causal_drugs.items(), key=lambda x: x[1], reverse=True)[:5]
        seed_drug_names = [d for d, _ in seed_drugs]
        cooccurrence_drugs = self.get_cooccurrence_drugs(seed_drug_names)
        
        # 5. 融合
        all_drugs = set(causal_drugs.keys()) | set(rag_drugs.keys()) | set(freq_drugs.keys()) | set(cooccurrence_drugs.keys())
        
        # 归一化
        def normalize(scores):
            if not scores:
                return {}
            max_val = max(scores.values())
            if max_val == 0:
                return scores
            return {k: v/max_val for k, v in scores.items()}
        
        causal_norm = normalize(causal_drugs)
        rag_norm = normalize(rag_drugs)
        freq_norm = normalize(freq_drugs)
        cooc_norm = normalize(cooccurrence_drugs)
        
        # 加权融合
        fused_scores = {}
        for drug in all_drugs:
            score = (
                self.config.causal_weight * causal_norm.get(drug, 0) +
                self.config.rag_weight * rag_norm.get(drug, 0) +
                self.config.frequency_weight * freq_norm.get(drug, 0) +
                self.config.pattern_weight * cooc_norm.get(drug, 0)
            )
            
            # 多源加成
            sources = sum([
                1 if causal_norm.get(drug, 0) > 0 else 0,
                1 if rag_norm.get(drug, 0) > 0 else 0,
                1 if freq_norm.get(drug, 0) > 0 else 0,
                1 if cooc_norm.get(drug, 0) > 0 else 0
            ])
            
            if sources >= 3:
                score *= 1.5
            elif sources >= 2:
                score *= 1.2
            
            fused_scores[drug] = score
        
        # 排序并返回
        sorted_drugs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        recommendations = [drug for drug, score in sorted_drugs if score > 0]
        
        return recommendations[:self.config.max_recommendations]
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估"""
        print("开始评估...")
        
        all_f1 = []
        all_precision = []
        all_recall = []
        results = []
        
        for idx, row in test_data.iterrows():
            diagnoses = self._parse_list(row['diagnoses'])
            ground_truth = self._parse_list(row['prescriptions'])
            
            if not ground_truth:
                continue
            
            # 推荐
            predicted = self.recommend(diagnoses)
            
            # 标准化
            gt_norm = {re.sub(r"[^a-z0-9\s]", " ", d.lower()).strip() for d in ground_truth}
            pred_norm = {re.sub(r"[^a-z0-9\s]", " ", d.lower()).strip() for d in predicted}
            
            # 移除空字符串
            gt_norm = {d for d in gt_norm if d}
            pred_norm = {d for d in pred_norm if d}
            
            # 计算指标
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
            'results': results
        }
        
        return summary

def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, default="real_data_sample/mimic_train.csv")
    parser.add_argument("--test_data", type=str, default="real_data_sample/mimic_test.csv")
    parser.add_argument("--output_file", type=str, default="results/optimized_v2_results.json")
    args = parser.parse_args()
    
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    # 加载数据
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data)} 条记录")
    print(f"测试数据: {len(test_data)} 条记录")
    
    # 创建系统
    config = OptimizedConfig()
    system = OptimizedCausalRAGSystem(config)
    
    # 构建索引
    system.build_index(train_data)
    
    # 评估
    results = system.evaluate(test_data)
    
    # 保存结果
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n优化系统 v2 评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"\nPACE-RAG (MIMIC-IV) F1: 0.4722")
    print(f"差距: {0.4722 - results['macro_f1']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()