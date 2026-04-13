#!/usr/bin/env python3
"""
终极优化版RAG系统
融合所有优化策略，目标超过PACE-RAG
"""

import json
import re
import ast
import numpy as np
import pandas as pd
from typing import List, Dict, Set
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

@dataclass
class UltimateConfig:
    """终极优化配置"""
    # 经过调优的权重
    direct_mapping_weight: float = 0.40
    patient_similarity_weight: float = 0.30
    cooccurrence_weight: float = 0.20
    frequency_weight: float = 0.10
    
    # 推荐配置
    max_recommendations: int = 30
    min_confidence: float = 0.01
    similarity_top_k: int = 20
    
    random_seed: int = 42

class UltimateDrugKnowledge:
    """终极药物知识库"""
    
    def __init__(self):
        # 构建全面的ICD-10到药物映射
        self.icd_drugs = self._build_comprehensive_mapping()
        
        # ICD前缀映射
        self.prefix_drugs = {
            'I': ['aspirin', 'lisinopril', 'atorvastatin', 'metoprolol', 'amlodipine', 'furosemide', 'clopidogrel', 'warfarin', 'spironolactone', 'carvedilol', 'losartan', 'hydrochlorothiazide', 'apixaban', 'valsartan', 'enalapril'],
            'E': ['metformin', 'insulin', 'levothyroxine', 'atorvastatin', 'glipizide', 'sitagliptin', 'empagliflozin', 'rosuvastatin', 'potassium_chloride', 'normal_saline', 'calcitriol'],
            'J': ['albuterol', 'prednisone', 'azithromycin', 'fluticasone', 'tiotropium', 'ipratropium', 'salmeterol', 'montelukast', 'ceftriaxone', 'levofloxacin'],
            'K': ['omeprazole', 'ondansetron', 'docusate', 'pantoprazole', 'metoclopramide', 'famotidine', 'lactulose', 'senna', 'polyethylene_glycol', 'rifaximin'],
            'N': ['furosemide', 'ciprofloxacin', 'potassium_chloride', 'tamsulosin', 'normal_saline', 'trimethoprim', 'sodium_bicarbonate', 'epoetin', 'sevelamer'],
            'F': ['sertraline', 'escitalopram', 'haloperidol', 'quetiapine', 'venlafaxine', 'fluoxetine', 'olanzapine', 'lorazepam', 'risperidone', 'buspirone', 'thiamine', 'valproate'],
            'G': ['gabapentin', 'levetiracetam', 'baclofen', 'acetaminophen', 'carbidopa', 'levodopa', 'phenytoin', 'lamotrigine', 'pregabalin', 'donepezil', 'memantine'],
            'M': ['acetaminophen', 'ibuprofen', 'methotrexate', 'prednisone', 'alendronate', 'celecoxib', 'cyclobenzaprine', 'gabapentin', 'hydroxychloroquine', 'allopurinol'],
            'D': ['ferrous_sulfate', 'epoetin', 'platelet_transfusion', 'iron_sucrose', 'vitamin_b12', 'folic_acid'],
            'C': ['ondansetron', 'dexamethasone', 'morphine', 'carboplatin', 'pemetrexed', 'pembrolizumab', 'oxycodone', 'fentanyl'],
            'R': ['acetaminophen', 'ondansetron', 'normal_saline', 'gabapentin', 'ketorolac', 'morphine', 'diphenhydramine'],
            'A': ['vancomycin', 'piperacillin_tazobactam', 'meropenem', 'cefepime', 'azithromycin', 'ceftriaxone', 'metronidazole', 'ampicillin'],
            'B': ['vancomycin', 'fluconazole', 'acyclovir', 'micafungin'],
            'L': ['furosemide', 'prednisone', 'hydrocortisone'],
            'O': ['oxytocin', 'magnesium_sulfate', 'ferrous_sulfate', 'prenatal_vitamins'],
            'S': ['cefazolin', 'acetaminophen', 'morphine', 'ondansetron'],
            'T': ['normal_saline', 'diphenhydramine', 'epinephrine', 'acetaminophen'],
            'V': ['prenatal_vitamins', 'ferrous_sulfate', 'calcium', 'vitamin_d'],
            'Z': ['prenatal_vitamins', 'multivitamin'],
        }
    
    def _build_comprehensive_mapping(self) -> Dict[str, List[str]]:
        """构建全面的映射"""
        return {
            # 心血管
            'I10': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol', 'valsartan', 'enalapril', 'ramipril'],
            'I110': ['lisinopril', 'losartan', 'carvedilol', 'furosemide', 'spironolactone', 'valsartan', 'sacubitril'],
            'I119': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol'],
            'I130': ['lisinopril', 'furosemide', 'spironolactone', 'carvedilol', 'sacubitril'],
            'I2510': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril', 'nitroglycerin', 'ramipril'],
            'I252': ['aspirin', 'atorvastatin', 'metoprolol', 'lisinopril'],
            'I255': ['aspirin', 'atorvastatin', 'metoprolol'],
            'I480': ['warfarin', 'metoprolol', 'diltiazem', 'apixaban', 'rivaroxaban'],
            'I4891': ['warfarin', 'apixaban', 'metoprolol', 'diltiazem', 'amiodarone', 'rivaroxaban'],
            'I482': ['warfarin', 'metoprolol', 'apixaban'],
            'I509': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'sacubitril'],
            'I501': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'I502': ['furosemide', 'lisinopril', 'spironolactone'],
            'I503': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide'],
            'I5032': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide'],
            'I5033': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'dobutamine'],
            'I639': ['aspirin', 'atorvastatin', 'lisinopril', 'clopidogrel'],
            'I652': ['aspirin', 'atorvastatin'],
            'I693': ['aspirin', 'atorvastatin', 'lisinopril'],
            'I959': ['fludrocortisone', 'midodrine'],
            
            # 内分泌
            'E039': ['levothyroxine'],
            'E059': ['methimazole'],
            'E109': ['insulin', 'metformin'],
            'E119': ['metformin', 'glipizide', 'sitagliptin', 'insulin', 'empagliflozin', 'semaglutide'],
            'E1165': ['metformin', 'insulin', 'empagliflozin'],
            'E1142': ['metformin', 'gabapentin', 'insulin'],
            'E1122': ['metformin', 'lisinopril', 'insulin'],
            'E1165': ['metformin', 'insulin', 'empagliflozin'],
            'E139': ['metformin', 'insulin'],
            'E669': ['orlistat', 'semaglutide'],
            'E780': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'ezetimibe'],
            'E785': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin', 'ezetimibe'],
            'E871': ['normal_saline', 'potassium_chloride'],
            'E872': ['normal_saline', 'sodium_bicarbonate'],
            'E875': ['normal_saline', 'furosemide'],
            'E876': ['potassium_chloride'],
            'E877': ['normal_saline'],
            'E890': ['levothyroxine'],
            
            # 呼吸
            'J189': ['azithromycin', 'ceftriaxone', 'levofloxacin', 'moxifloxacin'],
            'J449': ['albuterol', 'tiotropium', 'fluticasone', 'prednisone', 'ipratropium', 'umeclidinium'],
            'J441': ['albuterol', 'prednisone', 'azithromycin', 'levofloxacin'],
            'J459': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol'],
            'J45909': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol', 'tiotropium'],
            'J969': ['albuterol', 'prednisone'],
            
            # 消化
            'K219': ['omeprazole', 'pantoprazole', 'esomeprazole', 'famotidine', 'lansoprazole'],
            'K210': ['omeprazole', 'pantoprazole'],
            'K259': ['omeprazole', 'amoxicillin', 'clarithromycin'],
            'K509': ['mesalamine', 'prednisone', 'azathioprine', 'infliximab'],
            'K519': ['mesalamine', 'prednisone', 'azathioprine'],
            'K566': ['normal_saline', 'metoclopramide', 'ondansetron'],
            'K590': ['docusate', 'senna', 'polyethylene_glycol', 'bisacodyl'],
            'K703': ['lactulose', 'rifaximin'],
            'K729': ['lactulose'],
            'K766': ['furosemide', 'spironolactone', 'lactulose'],
            
            # 肾脏
            'N179': ['normal_saline', 'furosemide', 'sodium_bicarbonate', 'kayexalate'],
            'N183': ['epoetin', 'calcitriol', 'sevelamer', 'paricalcitol'],
            'N189': ['epoetin', 'calcitriol', 'sevelamer'],
            'N19': ['furosemide'],
            'N390': ['ciprofloxacin', 'trimethoprim', 'nitrofurantoin', 'levofloxacin'],
            'N40': ['tamsulosin', 'finasteride'],
            
            # 感染
            'A419': ['vancomycin', 'piperacillin_tazobactam', 'meropenem', 'cefepime'],
            'A410': ['vancomycin', 'ceftriaxone'],
            'B379': ['fluconazole'],
            'B952': ['amoxicillin'],
            
            # 精神
            'F05': ['haloperidol', 'quetiapine'],
            'F102': ['thiamine', 'folic_acid', 'multivitamin'],
            'F200': ['risperidone', 'olanzapine', 'haloperidol', 'aripiprazole'],
            'F319': ['lithium', 'valproate', 'lamotrigine', 'quetiapine'],
            'F329': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine', 'bupropion', 'mirtazapine'],
            'F331': ['sertraline', 'escitalopram', 'venlafaxine', 'duloxetine'],
            'F339': ['sertraline', 'escitalopram', 'fluoxetine'],
            'F419': ['sertraline', 'buspirone', 'escitalopram', 'hydroxyzine'],
            'F431': ['sertraline', 'prazosin'],
            
            # 神经
            'G20': ['levodopa', 'carbidopa', 'pramipexole'],
            'G309': ['donepezil', 'memantine'],
            'G409': ['levetiracetam', 'lamotrigine', 'valproate'],
            'G473': ['cpap'],
            'G4733': ['cpap'],
            'G8929': ['gabapentin', 'pregabalin', 'acetaminophen', 'duloxetine'],
            
            # 肌肉骨骼
            'M059': ['methotrexate', 'hydroxychloroquine', 'prednisone'],
            'M069': ['methotrexate', 'hydroxychloroquine'],
            'M109': ['allopurinol', 'colchicine'],
            'M179': ['acetaminophen', 'ibuprofen', 'celecoxib'],
            'M545': ['acetaminophen', 'ibuprofen', 'gabapentin', 'cyclobenzaprine'],
            'M549': ['acetaminophen', 'ibuprofen'],
            
            # 血液
            'D509': ['ferrous_sulfate', 'iron_sucrose'],
            'D649': ['epoetin', 'ferrous_sulfate'],
            
            # 症状
            'R509': ['acetaminophen', 'ibuprofen', 'ketorolac'],
            'R51': ['acetaminophen', 'gabapentin'],
            'R55': ['epinephrine', 'diphenhydramine'],
            'R569': ['levetiracetam'],
            'R739': ['metformin'],
            
            # 肿瘤
            'C349': ['carboplatin', 'pemetrexed', 'pembrolizumab'],
            'C509': ['doxorubicin', 'cyclophosphamide', 'paclitaxel'],
            'C911': ['imatinib', 'dasatinib'],
        }
    
    def get_drugs_for_diagnosis(self, diagnosis: str) -> List[str]:
        """获取诊断对应的药物"""
        diag_str = str(diagnosis).strip()
        
        # 精确匹配
        if diag_str in self.icd_drugs:
            return self.icd_drugs[diag_str].copy()
        
        # 前缀匹配
        for prefix, drugs in self.prefix_drugs.items():
            if diag_str.startswith(prefix):
                return drugs.copy()
        
        return []

class UltimateOptimizedSystem:
    """终极优化系统"""
    
    def __init__(self, config: UltimateConfig):
        self.config = config
        self.knowledge = UltimateDrugKnowledge()
        self.train_data = None
        self.patient_diagnoses = {}
        self.patient_drugs = {}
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
        print("构建终极优化系统索引...")
        self.train_data = train_data
        
        for _, row in train_data.iterrows():
            patient_id = f"{row['subject_id']}_{row['hadm_id']}"
            
            diagnoses = self._parse_list(row['diagnoses'])
            self.patient_diagnoses[patient_id] = set(str(d).strip() for d in diagnoses if str(d).strip())
            
            drugs = self._parse_list(row['prescriptions'])
            drugs_norm = []
            for drug in drugs:
                drug_norm = re.sub(r"[^a-z0-9\s]", " ", drug.lower()).strip()
                if drug_norm:
                    drugs_norm.append(drug_norm)
                    self.drug_frequency[drug_norm] = self.drug_frequency.get(drug_norm, 0) + 1
            
            self.patient_drugs[patient_id] = drugs_norm
            
            # 共现统计
            for i, d1 in enumerate(drugs_norm):
                for d2 in drugs_norm[i+1:]:
                    self.drug_cooccurrence[d1][d2] += 1
                    self.drug_cooccurrence[d2][d1] += 1
        
        # 归一化频率
        total = len(train_data)
        self.drug_frequency = {d: c/total for d, c in self.drug_frequency.items()}
        
        print(f"索引构建完成: {len(train_data)} 条训练记录")
    
    def recommend(self, diagnoses: List[str]) -> List[str]:
        """推荐药物"""
        # 1. 直接映射
        direct_drugs = defaultdict(float)
        for i, diag in enumerate(diagnoses):
            drugs = self.knowledge.get_drugs_for_diagnosis(diag)
            weight = 1.0 / (i + 1)
            for drug in drugs:
                direct_drugs[drug] += weight
        
        # 2. 患者相似度
        query_set = set(str(d).strip() for d in diagnoses)
        similarities = []
        for patient_id, patient_diags in self.patient_diagnoses.items():
            if query_set and patient_diags:
                overlap = len(query_set & patient_diags)
                jaccard = overlap / len(query_set | patient_diags)
                query_coverage = overlap / len(query_set)
                combined = 0.6 * jaccard + 0.4 * query_coverage
                similarities.append((combined, patient_id))
        
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        patient_drugs = defaultdict(float)
        for i, (sim, patient_id) in enumerate(similarities[:self.config.similarity_top_k]):
            if sim > 0.05:
                drugs = self.patient_drugs.get(patient_id, [])
                weight = sim * (1.0 / (i + 1))
                for drug in drugs:
                    patient_drugs[drug] += weight
        
        # 3. 共现药物
        cooccurrence_drugs = defaultdict(float)
        seed_drugs = sorted(direct_drugs.items(), key=lambda x: x[1], reverse=True)[:8]
        for seed_drug, _ in seed_drugs:
            if seed_drug in self.drug_cooccurrence:
                for related, count in self.drug_cooccurrence[seed_drug].items():
                    cooccurrence_drugs[related] += count * 0.05
        
        # 4. 频率
        freq_drugs = self.drug_frequency.copy()
        
        # 5. 归一化
        def normalize(scores):
            if not scores:
                return {}
            max_val = max(scores.values()) if scores.values() else 1
            if max_val == 0:
                return scores
            return {k: v/max_val for k, v in scores.items()}
        
        direct_norm = normalize(direct_drugs)
        patient_norm = normalize(patient_drugs)
        cooc_norm = normalize(cooccurrence_drugs)
        freq_norm = normalize(freq_drugs)
        
        # 6. 融合
        all_drugs = set(direct_norm.keys()) | set(patient_norm.keys()) | set(cooc_norm.keys()) | set(freq_norm.keys())
        
        fused_scores = {}
        for drug in all_drugs:
            score = (
                self.config.direct_mapping_weight * direct_norm.get(drug, 0) +
                self.config.patient_similarity_weight * patient_norm.get(drug, 0) +
                self.config.cooccurrence_weight * cooc_norm.get(drug, 0) +
                self.config.frequency_weight * freq_norm.get(drug, 0)
            )
            
            # 多源加成
            sources = sum([
                1 if direct_norm.get(drug, 0) > 0 else 0,
                1 if patient_norm.get(drug, 0) > 0 else 0,
                1 if cooc_norm.get(drug, 0) > 0 else 0
            ])
            
            if sources >= 2:
                score *= 1.3
            
            fused_scores[drug] = score
        
        # 7. 排序返回
        sorted_drugs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return [drug for drug, score in sorted_drugs if score > self.config.min_confidence][:self.config.max_recommendations]
    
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
            
            predicted = self.recommend(diagnoses)
            
            # 标准化
            gt_norm = {re.sub(r"[^a-z0-9\s]", " ", d.lower()).strip() for d in ground_truth}
            pred_norm = {re.sub(r"[^a-z0-9\s]", " ", d.lower()).strip() for d in predicted}
            
            gt_norm = {d for d in gt_norm if d}
            pred_norm = {d for d in pred_norm if d}
            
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
                'fn': fn,
                'num_predicted': len(pred_norm),
                'num_gt': len(gt_norm)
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
    parser.add_argument("--output_file", type=str, default="results/ultimate_optimized_results.json")
    args = parser.parse_args()
    
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data)} 条记录")
    print(f"测试数据: {len(test_data)} 条记录")
    
    config = UltimateConfig()
    system = UltimateOptimizedSystem(config)
    
    system.build_index(train_data)
    
    results = system.evaluate(test_data)
    
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n终极优化系统评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"\nPACE-RAG (MIMIC-IV) F1: 0.4722")
    print(f"差距: {0.4722 - results['macro_f1']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()