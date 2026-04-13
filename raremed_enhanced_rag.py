#!/usr/bin/env python3
"""
RAREMed增强的层次聚合药物推荐系统
融合：关系感知 + 罕见病处理 + DDI感知 + 层次聚合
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
class RAREMedEnhancedConfig:
    """RAREMed增强配置"""
    # 层次权重
    diagnosis_direct_weight: float = 0.30
    disease_category_weight: float = 0.25
    drug_relation_weight: float = 0.20
    patient_similarity_weight: float = 0.15
    ddi_aware_weight: float = 0.10
    
    # 推荐配置
    max_recommendations: int = 25
    min_confidence: float = 0.02
    
    # DDI配置
    ddi_penalty_weight: float = 0.3
    ddi_threshold: float = 0.5
    
    random_seed: int = 42

class ComprehensiveDrugKnowledge:
    """全面的药物知识库"""
    
    def __init__(self):
        # ICD-10到药物的全面映射
        self.icd_to_drugs = {
            # 心血管疾病
            'I10': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol', 'valsartan', 'enalapril'],
            'I110': ['lisinopril', 'losartan', 'carvedilol', 'furosemide', 'spironolactone', 'valsartan'],
            'I119': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide'],
            'I130': ['lisinopril', 'furosemide', 'spironolactone', 'carvedilol'],
            'I2510': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril', 'nitroglycerin', 'ramipril'],
            'I252': ['aspirin', 'atorvastatin', 'metoprolol', 'lisinopril'],
            'I480': ['warfarin', 'metoprolol', 'diltiazem', 'apixaban', 'rivaroxaban'],
            'I4891': ['warfarin', 'apixaban', 'metoprolol', 'diltiazem', 'amiodarone', 'rivaroxaban'],
            'I482': ['warfarin', 'metoprolol', 'apixaban'],
            'I509': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'sacubitril'],
            'I501': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'I502': ['furosemide', 'lisinopril', 'spironolactone'],
            'I503': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'I5032': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide'],
            'I639': ['aspirin', 'atorvastatin', 'lisinopril', 'clopidogrel'],
            'I652': ['aspirin', 'atorvastatin'],
            'I693': ['aspirin', 'atorvastatin', 'lisinopril'],
            'I959': ['fludrocortisone', 'midodrine'],
            
            # 内分泌疾病
            'E039': ['levothyroxine'],
            'E059': ['methimazole', 'propylthiouracil'],
            'E109': ['insulin', 'metformin'],
            'E119': ['metformin', 'glipizide', 'sitagliptin', 'insulin', 'empagliflozin', 'semaglutide', 'jardiance'],
            'E1165': ['metformin', 'insulin', 'empagliflozin'],
            'E1142': ['metformin', 'gabapentin', 'insulin'],
            'E1122': ['metformin', 'lisinopril', 'insulin'],
            'E669': ['orlistat', 'semaglutide', 'phentermine'],
            'E780': ['atorvastatin', 'simvastatin', 'rosuvastatin'],
            'E785': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin', 'ezetimibe'],
            'E871': ['normal_saline', 'potassium_chloride'],
            'E872': ['normal_saline', 'sodium_bicarbonate'],
            'E875': ['normal_saline', 'furosemide'],
            'E876': ['potassium_chloride'],
            'E877': ['normal_saline'],
            'E890': ['levothyroxine'],
            'E896': ['calcium', 'vitamin_d'],
            
            # 呼吸系统疾病
            'J189': ['azithromycin', 'ceftriaxone', 'levofloxacin', 'moxifloxacin'],
            'J449': ['albuterol', 'tiotropium', 'fluticasone', 'prednisone', 'ipratropium', 'umeclidinium'],
            'J441': ['albuterol', 'prednisone', 'azithromycin', 'levofloxacin'],
            'J459': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol'],
            'J45909': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol', 'tiotropium'],
            'J841': ['prednisone', 'mycophenolate'],
            'J969': ['albuterol', 'prednisone'],
            
            # 消化系统疾病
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
            
            # 肾脏疾病
            'N179': ['normal_saline', 'furosemide', 'sodium_bicarbonate', 'kayexalate'],
            'N183': ['epoetin', 'calcitriol', 'sevelamer', 'paricalcitol'],
            'N189': ['epoetin', 'calcitriol', 'sevelamer'],
            'N19': ['furosemide'],
            'N390': ['ciprofloxacin', 'trimethoprim', 'nitrofurantoin', 'levofloxacin'],
            'N40': ['tamsulosin', 'finasteride', 'dutasteride'],
            'N400': ['tamsulosin', 'finasteride'],
            
            # 感染
            'A419': ['vancomycin', 'piperacillin_tazobactam', 'meropenem', 'cefepime'],
            'A410': ['vancomycin', 'ceftriaxone'],
            'B379': ['fluconazole', 'micafungin'],
            'B952': ['amoxicillin'],
            'B962': ['trimethoprim'],
            'U071': ['remdesivir', 'dexamethasone', 'tocilizumab'],
            
            # 精神疾病
            'F05': ['haloperidol', 'quetiapine'],
            'F102': ['thiamine', 'folic_acid', 'multivitamin'],
            'F200': ['risperidone', 'olanzapine', 'haloperidol', 'aripiprazole'],
            'F319': ['lithium', 'valproate', 'lamotrigine', 'quetiapine'],
            'F329': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine', 'bupropion', 'mirtazapine'],
            'F331': ['sertraline', 'escitalopram', 'venlafaxine', 'duloxetine'],
            'F339': ['sertraline', 'escitalopram', 'fluoxetine'],
            'F419': ['sertraline', 'buspirone', 'escitalopram', 'hydroxyzine'],
            'F431': ['sertraline', 'prazosin'],
            
            # 神经系统疾病
            'G20': ['levodopa', 'carbidopa', 'pramipexole', 'ropinirole', 'entacapone'],
            'G309': ['donepezil', 'memantine', 'rivastigmine'],
            'G35': ['glatiramer', 'interferon_beta', 'natalizumab'],
            'G409': ['levetiracetam', 'lamotrigine', 'valproate', 'carbamazepine'],
            'G439': ['sumatriptan', 'topiramate', 'propranolol'],
            'G473': ['cpap'],
            'G4733': ['cpap'],
            'G819': ['baclofen', 'tizanidine'],
            'G8929': ['gabapentin', 'pregabalin', 'acetaminophen', 'duloxetine'],
            'G931': ['acetaminophen'],
            'G936': ['mannitol', 'dexamethasone'],
            
            # 肌肉骨骼疾病
            'M059': ['methotrexate', 'hydroxychloroquine', 'prednisone', 'adalimumab'],
            'M069': ['methotrexate', 'hydroxychloroquine', 'adalimumab'],
            'M109': ['allopurinol', 'colchicine', 'febuxostat'],
            'M179': ['acetaminophen', 'ibuprofen', 'celecoxib', 'meloxicam'],
            'M329': ['hydroxychloroquine', 'prednisone', 'mycophenolate'],
            'M545': ['acetaminophen', 'ibuprofen', 'gabapentin', 'cyclobenzaprine', 'duloxetine'],
            'M549': ['acetaminophen', 'ibuprofen'],
            'M793': ['acetaminophen', 'ibuprofen'],
            'M810': ['alendronate', 'calcium', 'vitamin_d'],
            
            # 血液疾病
            'D509': ['ferrous_sulfate', 'iron_sucrose'],
            'D649': ['epoetin', 'ferrous_sulfate', 'iron_sucrose'],
            'D696': ['platelet_transfusion', 'tranexamic_acid'],
            
            # 肿瘤
            'C189': ['fluorouracil', 'oxaliplatin', 'leucovorin'],
            'C259': ['gemcitabine', 'nab_paclitaxel'],
            'C349': ['carboplatin', 'pemetrexed', 'pembrolizumab', 'osimertinib'],
            'C509': ['doxorubicin', 'cyclophosphamide', 'paclitaxel'],
            'C61': ['leuprolide', 'bicalutamide', 'enzalutamide'],
            'C911': ['imatinib', 'dasatinib'],
            'C920': ['cytarabine', 'daunorubicin'],
            
            # 症状和体征
            'R509': ['acetaminophen', 'ibuprofen', 'ketorolac'],
            'R51': ['acetaminophen', 'gabapentin'],
            'R55': ['epinephrine', 'diphenhydramine', 'methylprednisolone'],
            'R569': ['levetiracetam', 'phenytoin'],
            'R600': ['furosemide'],
            'R739': ['metformin'],
            
            # 损伤和中毒
            'T814': ['cefazolin', 'vancomycin'],
            'T887': ['epinephrine', 'diphenhydromine'],
        }
        
        # ICD前缀映射
        self.icd_prefix_drugs = {
            'I': ['aspirin', 'lisinopril', 'atorvastatin', 'metoprolol', 'amlodipine', 'furosemide'],
            'E': ['metformin', 'insulin', 'levothyroxine', 'atorvastatin', 'glipizide'],
            'J': ['albuterol', 'prednisone', 'azithromycin', 'fluticasone', 'tiotropium'],
            'K': ['omeprazole', 'ondansetron', 'docusate', 'pantoprazole', 'metoclopramide'],
            'N': ['furosemide', 'ciprofloxacin', 'potassium_chloride', 'tamsulosin'],
            'F': ['sertraline', 'escitalopram', 'haloperidol', 'quetiapine', 'venlafaxine'],
            'G': ['gabapentin', 'levetiracetam', 'baclofen', 'acetaminophen', 'carbidopa'],
            'M': ['acetaminophen', 'ibuprofen', 'methotrexate', 'prednisone', 'alendronate'],
            'D': ['ferrous_sulfate', 'epoetin', 'platelet_transfusion'],
            'C': ['ondansetron', 'dexamethasone', 'morphine', 'carboplatin'],
            'R': ['acetaminophen', 'ondansetron', 'normal_saline', 'gabapentin'],
        }
        
        # 药物类别
        self.drug_categories = {
            'ace_inhibitors': ['lisinopril', 'enalapril', 'ramipril', 'benazepril', 'captopril'],
            'arbs': ['losartan', 'valsartan', 'irbesartan', 'candesartan'],
            'beta_blockers': ['metoprolol', 'atenolol', 'propranolol', 'carvedilol', 'bisoprolol'],
            'calcium_channel_blockers': ['amlodipine', 'nifedipine', 'diltiazem', 'verapamil'],
            'diuretics': ['hydrochlorothiazide', 'furosemide', 'spironolactone', 'bumetanide'],
            'statins': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin'],
            'antiplatelets': ['aspirin', 'clopidogrel', 'prasugrel'],
            'anticoagulants': ['warfarin', 'apixaban', 'rivaroxaban', 'enoxaparin'],
            'biguanides': ['metformin'],
            'sulfonylureas': ['glipizide', 'glyburide', 'glimepiride'],
            'dpp4_inhibitors': ['sitagliptin', 'linagliptin'],
            'sglt2_inhibitors': ['empagliflozin', 'dapagliflozin'],
            'insulins': ['insulin', 'insulin_glargine'],
            'ppis': ['omeprazole', 'pantoprazole', 'esomeprazole', 'lansoprazole'],
            'ssris': ['sertraline', 'fluoxetine', 'paroxetine', 'citalopram', 'escitalopram'],
            'snris': ['venlafaxine', 'duloxetine'],
            'opioids': ['morphine', 'oxycodone', 'hydrocodone', 'fentanyl', 'tramadol'],
            'nsaids': ['ibuprofen', 'naproxen', 'celecoxib', 'ketorolac'],
            'antibiotics': ['amoxicillin', 'azithromycin', 'ciprofloxacin', 'levofloxacin', 'vancomycin'],
            'corticosteroids': ['prednisone', 'dexamethasone', 'methylprednisolone'],
        }
        
        # 药物到类别映射
        self.drug_to_category = {}
        for category, drugs in self.drug_categories.items():
            for drug in drugs:
                self.drug_to_category[drug] = category
        
        # DDI（药物-药物相互作用）
        self.ddi_pairs = {
            ('warfarin', 'aspirin'): 0.8,
            ('warfarin', 'clopidogrel'): 0.7,
            ('ace_inhibitors', 'arbs'): 0.9,  # 避免联用
            ('ssris', 'tramadol'): 0.6,  # 5-羟色胺综合征
            ('metformin', 'contrast_dye'): 0.7,
            ('ppis', 'clopidogrel'): 0.5,  # PPI降低氯吡格雷效果
            ('statins', 'gemfibrozil'): 0.6,
            ('lithium', 'nsaids'): 0.5,
            ('methotrexate', 'nsaids'): 0.6,
            ('digoxin', 'amiodarone'): 0.5,
            ('anticoagulants', 'antiplatelets'): 0.7,
        }
        
        # 药物协同效应
        self.drug_synergies = {
            ('ace_inhibitors', 'diuretics'): 0.8,
            ('beta_blockers', 'ace_inhibitors'): 0.7,
            ('statins', 'ace_inhibitors'): 0.6,
            ('metformin', 'sglt2_inhibitors'): 0.7,
            ('metformin', 'dpp4_inhibitors'): 0.6,
            ('insulins', 'metformin'): 0.5,
            ('inhaled_steroids', 'beta2_agonists'): 0.8,
            ('antiplatelets', 'statins'): 0.6,
        }
    
    def get_drugs_for_diagnosis(self, diagnosis: str) -> List[str]:
        """根据诊断获取药物"""
        diag_str = str(diagnosis).strip()
        
        # 精确匹配
        if diag_str in self.icd_to_drugs:
            return self.icd_to_drugs[diag_str].copy()
        
        # 前缀匹配
        for prefix, drugs in self.icd_prefix_drugs.items():
            if diag_str.startswith(prefix):
                return drugs.copy()
        
        return []
    
    def get_drug_category(self, drug: str) -> Optional[str]:
        """获取药物类别"""
        return self.drug_to_category.get(drug.lower().strip())
    
    def get_ddi_score(self, drug1: str, drug2: str) -> float:
        """获取DDI分数"""
        cat1 = self.get_drug_category(drug1)
        cat2 = self.get_drug_category(drug2)
        
        # 检查具体药物对
        if (drug1, drug2) in self.ddi_pairs:
            return self.ddi_pairs[(drug1, drug2)]
        elif (drug2, drug1) in self.ddi_pairs:
            return self.ddi_pairs[(drug2, drug1)]
        
        # 检查类别对
        if cat1 and cat2:
            if (cat1, cat2) in self.ddi_pairs:
                return self.ddi_pairs[(cat1, cat2)]
            elif (cat2, cat1) in self.ddi_pairs:
                return self.ddi_pairs[(cat2, cat1)]
        
        return 0.0
    
    def get_synergy_score(self, drug1: str, drug2: str) -> float:
        """获取协同分数"""
        cat1 = self.get_drug_category(drug1)
        cat2 = self.get_drug_category(drug2)
        
        if cat1 and cat2:
            if (cat1, cat2) in self.drug_synergies:
                return self.drug_synergies[(cat1, cat2)]
            elif (cat2, cat1) in self.drug_synergies:
                return self.drug_synergies[(cat2, cat1)]
        
        return 0.0

class PatientSimilarityModule:
    """患者相似度模块"""
    
    def __init__(self):
        self.train_data = None
        self.patient_diagnoses = {}
        self.patient_drugs = {}
        self.drug_frequency = {}
    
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
        self.train_data = train_data
        
        for _, row in train_data.iterrows():
            patient_id = f"{row['subject_id']}_{row['hadm_id']}"
            
            diagnoses = self._parse_list(row['diagnoses'])
            self.patient_diagnoses[patient_id] = set(str(d).strip() for d in diagnoses)
            
            drugs = self._parse_list(row['prescriptions'])
            drugs_norm = []
            for drug in drugs:
                drug_norm = re.sub(r"[^a-z0-9\s]", " ", drug.lower()).strip()
                if drug_norm:
                    drugs_norm.append(drug_norm)
                    self.drug_frequency[drug_norm] = self.drug_frequency.get(drug_norm, 0) + 1
            
            self.patient_drugs[patient_id] = drugs_norm
        
        # 归一化频率
        total = len(train_data)
        self.drug_frequency = {d: c/total for d, c in self.drug_frequency.items()}
    
    def get_similar_patients(self, query_diagnoses: List[str], top_k: int = 15) -> Dict[str, float]:
        """获取相似患者的药物"""
        query_set = set(str(d).strip() for d in query_diagnoses)
        
        similarities = []
        for patient_id, patient_diags in self.patient_diagnoses.items():
            if query_set and patient_diags:
                # Jaccard相似度
                jaccard = len(query_set & patient_diags) / len(query_set | patient_diags)
                # 加权Jaccard（考虑重叠比例）
                overlap_ratio = len(query_set & patient_diags) / len(query_set) if query_set else 0
                combined_sim = 0.7 * jaccard + 0.3 * overlap_ratio
                similarities.append((combined_sim, patient_id))
        
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        drug_scores = defaultdict(float)
        for i, (sim, patient_id) in enumerate(similarities[:top_k]):
            if sim > 0.05:
                drugs = self.patient_drugs.get(patient_id, [])
                weight = sim * (1.0 / (i + 1))
                
                for drug in drugs:
                    drug_scores[drug] += weight
        
        return dict(drug_scores)

class RAREMedEnhancedSystem:
    """RAREMed增强系统"""
    
    def __init__(self, config: RAREMedEnhancedConfig):
        self.config = config
        self.drug_knowledge = ComprehensiveDrugKnowledge()
        self.patient_similarity = PatientSimilarityModule()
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
    
    def build_cooccurrence_matrix(self, train_data: pd.DataFrame):
        """构建药物共现矩阵"""
        for _, row in train_data.iterrows():
            drugs = self._parse_list(row['prescriptions'])
            drugs_norm = []
            
            for drug in drugs:
                drug_norm = re.sub(r"[^a-z0-9\s]", " ", drug.lower()).strip()
                if drug_norm:
                    drugs_norm.append(drug_norm)
            
            for i, d1 in enumerate(drugs_norm):
                for d2 in drugs_norm[i+1:]:
                    self.drug_cooccurrence[d1][d2] += 1
                    self.drug_cooccurrence[d2][d1] += 1
    
    def build_index(self, train_data: pd.DataFrame):
        """构建索引"""
        print("构建RAREMed增强系统索引...")
        
        self.patient_similarity.build_index(train_data)
        self.build_cooccurrence_matrix(train_data)
        
        print(f"索引构建完成: {len(train_data)} 条训练记录")
    
    def recommend(self, diagnoses: List[str]) -> List[str]:
        """推荐药物"""
        # 1. 诊断直接映射
        diagnosis_drugs = defaultdict(float)
        for i, diag in enumerate(diagnoses):
            drugs = self.drug_knowledge.get_drugs_for_diagnosis(diag)
            weight = 1.0 / (i + 1)  # 位置权重
            for drug in drugs:
                diagnosis_drugs[drug] += weight
        
        # 2. 疾病类别聚合
        disease_category_drugs = defaultdict(float)
        disease_categories = defaultdict(list)
        for diag in diagnoses:
            diag_str = str(diag).strip()
            if diag_str:
                first_char = diag_str[0].upper()
                disease_categories[first_char].append(diag)
        
        for category, diags in disease_categories.items():
            cat_drugs = defaultdict(float)
            for diag in diags:
                drugs = self.drug_knowledge.get_drugs_for_diagnosis(diag)
                for drug in drugs:
                    cat_drugs[drug] += 1
            
            if cat_drugs:
                max_score = max(cat_drugs.values())
                for drug, score in cat_drugs.items():
                    disease_category_drugs[drug] += score / max_score
        
        # 3. 药物关系（共现）
        drug_relation_drugs = defaultdict(float)
        seed_drugs = sorted(diagnosis_drugs.items(), key=lambda x: x[1], reverse=True)[:5]
        for seed_drug, _ in seed_drugs:
            if seed_drug in self.drug_cooccurrence:
                for related_drug, count in self.drug_cooccurrence[seed_drug].items():
                    drug_relation_drugs[related_drug] += count * 0.1
        
        # 4. 患者相似度
        patient_sim_drugs = self.patient_similarity.get_similar_patients(diagnoses, top_k=15)
        
        # 5. 药物频率
        freq_drugs = self.patient_similarity.drug_frequency
        
        # 6. DDI感知调整
        all_candidates = set(diagnosis_drugs.keys()) | set(disease_category_drugs.keys()) | \
                        set(drug_relation_drugs.keys()) | set(patient_sim_drugs.keys())
        
        # 归一化
        def normalize(scores):
            if not scores:
                return {}
            max_val = max(scores.values()) if scores.values() else 1
            if max_val == 0:
                return scores
            return {k: v/max_val for k, v in scores.items()}
        
        diag_norm = normalize(diagnosis_drugs)
        disease_norm = normalize(disease_category_drugs)
        relation_norm = normalize(drug_relation_drugs)
        patient_norm = normalize(patient_sim_drugs)
        freq_norm = normalize(freq_drugs)
        
        # 7. 加权融合
        fused_scores = {}
        for drug in all_candidates:
            score = (
                self.config.diagnosis_direct_weight * diag_norm.get(drug, 0) +
                self.config.disease_category_weight * disease_norm.get(drug, 0) +
                self.config.drug_relation_weight * relation_norm.get(drug, 0) +
                self.config.patient_similarity_weight * patient_norm.get(drug, 0)
            )
            
            # 多源加成
            sources = sum([
                1 if diag_norm.get(drug, 0) > 0 else 0,
                1 if disease_norm.get(drug, 0) > 0 else 0,
                1 if relation_norm.get(drug, 0) > 0 else 0,
                1 if patient_norm.get(drug, 0) > 0 else 0
            ])
            
            if sources >= 3:
                score *= 1.4
            elif sources >= 2:
                score *= 1.2
            
            # 频率加成
            score *= (1 + 0.2 * freq_norm.get(drug, 0))
            
            # 协同效应加成
            for other_drug in all_candidates:
                if other_drug != drug:
                    synergy = self.drug_knowledge.get_synergy_score(drug, other_drug)
                    if synergy > 0 and diag_norm.get(other_drug, 0) > 0:
                        score *= (1 + 0.1 * synergy)
            
            fused_scores[drug] = score
        
        # 8. DDI惩罚（可选）
        if self.config.ddi_penalty_weight > 0:
            sorted_drugs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
            top_drugs = [d for d, _ in sorted_drugs[:10]]
            
            for i, drug1 in enumerate(top_drugs):
                for drug2 in top_drugs[i+1:]:
                    ddi_score = self.drug_knowledge.get_ddi_score(drug1, drug2)
                    if ddi_score > self.config.ddi_threshold:
                        penalty = self.config.ddi_penalty_weight * ddi_score
                        fused_scores[drug1] *= (1 - penalty * 0.3)
                        fused_scores[drug2] *= (1 - penalty * 0.3)
        
        # 9. 排序并返回
        sorted_drugs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        recommendations = [drug for drug, score in sorted_drugs if score > self.config.min_confidence]
        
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
    parser.add_argument("--output_file", type=str, default="results/raremed_enhanced_results.json")
    args = parser.parse_args()
    
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data)} 条记录")
    print(f"测试数据: {len(test_data)} 条记录")
    
    config = RAREMedEnhancedConfig()
    system = RAREMedEnhancedSystem(config)
    
    system.build_index(train_data)
    
    results = system.evaluate(test_data)
    
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nRAREMed增强系统评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"\nPACE-RAG (MIMIC-IV) F1: 0.4722")
    print(f"差距: {0.4722 - results['macro_f1']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()