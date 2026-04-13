#!/usr/bin/env python3
"""
突破版本6 - 目标超过PACE-RAG
基于最佳版本final_optimized_v3进一步优化
"""

import json
import re
import ast
import numpy as np
import pandas as pd
from typing import List, Dict
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class BreakthroughV6System:
    """突破版本6系统"""
    
    def __init__(self):
        # 基于final_optimized_v3的最佳权重
        self.direct_weight = 0.35
        self.similarity_weight = 0.35
        self.cooccurrence_weight = 0.20
        self.frequency_weight = 0.10
        
        # 优化的推荐配置
        self.max_recommendations = 28  # 适度增加
        self.min_confidence = 0.009
        self.similarity_top_k = 23
        
        # 知识库
        self.icd_drugs = self._build_extended_icd_mapping()
        self.prefix_drugs = self._build_prefix_mapping()
        
        # 运行时数据
        self.train_data = None
        self.patient_diagnoses = {}
        self.patient_drugs = {}
        self.drug_frequency = {}
        self.drug_cooccurrence = defaultdict(lambda: defaultdict(float))
    
    def _build_extended_icd_mapping(self) -> Dict[str, List[str]]:
        """构建扩展的ICD映射"""
        # 从final_optimized_v3开始，添加更多映射
        base_mapping = {
            # 心血管
            'I10': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol', 'valsartan', 'enalapril', 'ramipril', 'benazepril'],
            'I110': ['lisinopril', 'losartan', 'carvedilol', 'furosemide', 'spironolactone', 'valsartan', 'sacubitril', 'bumetanide'],
            'I119': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol', 'valsartan'],
            'I130': ['lisinopril', 'furosemide', 'spironolactone', 'carvedilol', 'sacubitril', 'bumetanide'],
            'I132': ['lisinopril', 'furosemide', 'spironolactone', 'carvedilol'],
            'I200': ['aspirin', 'nitroglycerin', 'metoprolol', 'clopidogrel', 'atorvastatin'],
            'I209': ['aspirin', 'nitroglycerin', 'metoprolol', 'atorvastatin'],
            'I213': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril', 'ticagrelor'],
            'I214': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril'],
            'I219': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel'],
            'I2510': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril', 'nitroglycerin', 'ramipril', 'enalapril', 'ticagrelor'],
            'I252': ['aspirin', 'atorvastatin', 'metoprolol', 'lisinopril', 'clopidogrel'],
            'I255': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel'],
            'I258': ['aspirin', 'atorvastatin', 'metoprolol', 'lisinopril'],
            'I259': ['aspirin', 'atorvastatin', 'metoprolol'],
            'I480': ['warfarin', 'metoprolol', 'diltiazem', 'apixaban', 'rivaroxaban', 'amiodarone'],
            'I4891': ['warfarin', 'apixaban', 'metoprolol', 'diltiazem', 'amiodarone', 'rivaroxaban'],
            'I482': ['warfarin', 'metoprolol', 'apixaban', 'rivaroxaban'],
            'I489': ['warfarin', 'metoprolol', 'apixaban'],
            'I509': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'sacubitril', 'bumetanide', 'metoprolol'],
            'I501': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'metoprolol'],
            'I502': ['furosemide', 'lisinopril', 'spironolactone', 'bumetanide'],
            'I503': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'metoprolol'],
            'I5032': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'metoprolol'],
            'I5033': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'dobutamine'],
            'I504': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'I639': ['aspirin', 'atorvastatin', 'lisinopril', 'clopidogrel', 'amlodipine'],
            'I635': ['aspirin', 'atorvastatin', 'lisinopril', 'clopidogrel'],
            'I652': ['aspirin', 'atorvastatin', 'clopidogrel'],
            'I693': ['aspirin', 'atorvastatin', 'lisinopril', 'clopidogrel'],
            'I694': ['aspirin', 'atorvastatin', 'clopidogrel'],
            'I739': ['cilostazol', 'pentoxifylline', 'aspirin'],
            'I959': ['fludrocortisone', 'midodrine'],
            
            # 内分泌
            'E039': ['levothyroxine'],
            'E042': ['levothyroxine'],
            'E059': ['methimazole', 'propylthiouracil'],
            'E063': ['levothyroxine'],
            'E079': ['levothyroxine'],
            'E109': ['insulin', 'metformin'],
            'E1065': ['insulin', 'metformin'],
            'E119': ['metformin', 'glipizide', 'sitagliptin', 'insulin', 'empagliflozin', 'semaglutide', 'glimepiride', 'jardiance'],
            'E1165': ['metformin', 'insulin', 'empagliflozin', 'jardiance'],
            'E1142': ['metformin', 'gabapentin', 'insulin', 'pregabalin'],
            'E1122': ['metformin', 'lisinopril', 'insulin', 'atorvastatin', 'empagliflozin'],
            'E113': ['metformin', 'insulin', 'atorvastatin', 'lisinopril'],
            'E114': ['metformin', 'gabapentin', 'insulin'],
            'E139': ['metformin', 'insulin'],
            'E162': ['glucagon', 'diazoxide'],
            'E669': ['orlistat', 'semaglutide', 'phentermine'],
            'E660': ['orlistat', 'semaglutide'],
            'E780': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'ezetimibe', 'pravastatin'],
            'E785': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin', 'ezetimibe', 'fenofibrate'],
            'E782': ['atorvastatin', 'simvastatin', 'fenofibrate'],
            'E871': ['normal_saline', 'potassium_chloride', 'magnesium_sulfate'],
            'E870': ['normal_saline', 'sodium_bicarbonate'],
            'E872': ['normal_saline', 'sodium_bicarbonate'],
            'E875': ['normal_saline', 'furosemide'],
            'E876': ['potassium_chloride'],
            'E877': ['normal_saline'],
            'E890': ['levothyroxine'],
            'E896': ['calcium', 'vitamin_d', 'calcitriol'],
            
            # 呼吸
            'J189': ['azithromycin', 'ceftriaxone', 'levofloxacin', 'moxifloxacin', 'amoxicillin_clavulanate'],
            'J180': ['azithromycin', 'ceftriaxone', 'levofloxacin'],
            'J181': ['azithromycin', 'levofloxacin', 'moxifloxacin'],
            'J182': ['azithromycin', 'ceftriaxone'],
            'J449': ['albuterol', 'tiotropium', 'fluticasone', 'prednisone', 'ipratropium', 'umeclidinium', 'salmeterol', 'budesonide'],
            'J441': ['albuterol', 'prednisone', 'azithromycin', 'levofloxacin', 'ceftriaxone'],
            'J440': ['albuterol', 'prednisone', 'azithromycin', 'levofloxacin'],
            'J459': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol', 'tiotropium', 'budesonide'],
            'J45909': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol', 'tiotropium', 'budesonide'],
            'J4590': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol'],
            'J969': ['albuterol', 'prednisone'],
            'J960': ['albuterol', 'prednisone'],
            
            # 消化
            'K219': ['omeprazole', 'pantoprazole', 'esomeprazole', 'famotidine', 'lansoprazole', 'rabeprazole'],
            'K210': ['omeprazole', 'pantoprazole', 'esomeprazole'],
            'K259': ['omeprazole', 'amoxicillin', 'clarithromycin', 'metronidazole'],
            'K257': ['omeprazole', 'pantoprazole'],
            'K2970': ['omeprazole', 'pantoprazole'],
            'K509': ['mesalamine', 'prednisone', 'azathioprine', 'infliximab', 'adalimumab', 'vedolizumab'],
            'K519': ['mesalamine', 'prednisone', 'azathioprine', 'infliximab'],
            'K566': ['normal_saline', 'metoclopramide', 'ondansetron', 'promethazine'],
            'K5660': ['normal_saline', 'metoclopramide', 'ondansetron'],
            'K567': ['normal_saline', 'metoclopramide'],
            'K590': ['docusate', 'senna', 'polyethylene_glycol', 'bisacodyl', 'lactulose'],
            'K5900': ['docusate', 'senna', 'polyethylene_glycol', 'bisacodyl'],
            'K703': ['lactulose', 'rifaximin'],
            'K7030': ['lactulose', 'rifaximin'],
            'K729': ['lactulose', 'rifaximin'],
            'K766': ['furosemide', 'spironolactone', 'lactulose', 'rifaximin'],
            'K767': ['furosemide', 'spironolactone'],
            
            # 肾脏
            'N179': ['normal_saline', 'furosemide', 'sodium_bicarbonate', 'kayexalate'],
            'N170': ['normal_saline', 'furosemide'],
            'N171': ['normal_saline', 'furosemide', 'sodium_bicarbonate'],
            'N183': ['epoetin', 'calcitriol', 'sevelamer', 'paricalcitol'],
            'N184': ['epoetin', 'calcitriol', 'sevelamer'],
            'N185': ['epoetin', 'calcitriol', 'sevelamer'],
            'N189': ['epoetin', 'calcitriol', 'sevelamer'],
            'N19': ['furosemide'],
            'N390': ['ciprofloxacin', 'trimethoprim', 'nitrofurantoin', 'levofloxacin'],
            'N40': ['tamsulosin', 'finasteride', 'dutasteride'],
            'N400': ['tamsulosin', 'finasteride'],
            
            # 感染
            'A419': ['vancomycin', 'piperacillin_tazobactam', 'meropenem', 'cefepime', 'linezolid'],
            'A410': ['vancomycin', 'ceftriaxone', 'nafcillin'],
            'A411': ['vancomycin', 'nafcillin', 'cefazolin'],
            'B379': ['fluconazole', 'micafungin', 'caspofungin'],
            'B952': ['amoxicillin', 'amoxicillin_clavulanate'],
            'B962': ['trimethoprim'],
            'U071': ['remdesivir', 'dexamethasone', 'tocilizumab', 'baricitinib'],
            'U072': ['dexamethasone', 'tocilizumab'],
            
            # 精神
            'F05': ['haloperidol', 'quetiapine', 'olanzapine'],
            'F059': ['haloperidol', 'quetiapine'],
            'F102': ['thiamine', 'folic_acid', 'multivitamin'],
            'F1020': ['thiamine', 'folic_acid'],
            'F200': ['risperidone', 'olanzapine', 'haloperidol', 'aripiprazole', 'paliperidone'],
            'F319': ['lithium', 'valproate', 'lamotrigine', 'quetiapine', 'aripiprazole'],
            'F329': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine', 'bupropion', 'mirtazapine', 'duloxetine'],
            'F331': ['sertraline', 'escitalopram', 'venlafaxine', 'duloxetine', 'bupropion'],
            'F339': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine'],
            'F419': ['sertraline', 'buspirone', 'escitalopram', 'hydroxyzine', 'duloxetine'],
            'F431': ['sertraline', 'prazosin'],
            
            # 神经
            'G20': ['levodopa', 'carbidopa', 'pramipexole', 'ropinirole', 'entacapone', 'amantadine'],
            'G309': ['donepezil', 'memantine', 'rivastigmine', 'galantamine'],
            'G409': ['levetiracetam', 'lamotrigine', 'valproate', 'carbamazepine', 'lacosamide'],
            'G4090': ['levetiracetam', 'lamotrigine'],
            'G473': ['cpap'],
            'G4733': ['cpap'],
            'G8929': ['gabapentin', 'pregabalin', 'acetaminophen', 'duloxetine'],
            'G894': ['gabapentin', 'pregabalin'],
            
            # 肌肉骨骼
            'M059': ['methotrexate', 'hydroxychloroquine', 'prednisone', 'adalimumab', 'etanercept'],
            'M069': ['methotrexate', 'hydroxychloroquine', 'adalimumab'],
            'M109': ['allopurinol', 'colchicine', 'febuxostat'],
            'M179': ['acetaminophen', 'ibuprofen', 'celecoxib', 'meloxicam'],
            'M545': ['acetaminophen', 'ibuprofen', 'gabapentin', 'cyclobenzaprine', 'duloxetine'],
            'M549': ['acetaminophen', 'ibuprofen', 'gabapentin'],
            'M810': ['alendronate', 'calcium', 'vitamin_d', 'zoledronic_acid'],
            'M818': ['alendronate', 'calcium', 'vitamin_d'],
            
            # 血液
            'D509': ['ferrous_sulfate', 'iron_sucrose'],
            'D649': ['epoetin', 'ferrous_sulfate', 'iron_sucrose'],
            'D696': ['platelet_transfusion', 'tranexamic_acid'],
            
            # 症状
            'R509': ['acetaminophen', 'ibuprofen', 'ketorolac', 'morphine'],
            'R51': ['acetaminophen', 'gabapentin', 'ketorolac'],
            'R55': ['epinephrine', 'diphenhydromine', 'methylprednisolone'],
            'R569': ['levetiracetam', 'phenytoin'],
            'R739': ['metformin'],
            'R109': ['acetaminophen', 'ondansetron', 'ketorolac'],
            'R110': ['ondansetron', 'metoclopramide', 'promethazine'],
            
            # 肿瘤
            'C349': ['carboplatin', 'pemetrexed', 'pembrolizumab', 'osimertinib'],
            'C509': ['doxorubicin', 'cyclophosphamide', 'paclitaxel'],
            'C911': ['imatinib', 'dasatinib'],
            'C920': ['cytarabine', 'daunorubicin'],
            
            # Z代码
            'Z794': ['insulin', 'metformin'],
            'Z7901': ['warfarin', 'apixaban'],
            'Z7982': ['aspirin', 'clopidogrel'],
            'Z955': ['aspirin', 'clopidogrel', 'atorvastatin'],
            
            # 额外添加的常见诊断
            'I272': ['sildenafil', 'tadalafil', 'bosentan'],
            'I2720': ['sildenafil', 'tadalafil'],
            'I319': ['furosemide', 'lisinopril', 'carvedilol'],
            'I340': ['lisinopril', 'carvedilol', 'furosemide'],
            'I350': ['lisinopril', 'carvedilol'],
            'I429': ['lisinopril', 'carvedilol', 'spironolactone'],
            'I710': ['metoprolol', 'lisinopril', 'amlodipine'],
            'I712': ['metoprolol', 'lisinopril'],
            'I872': ['furosemide', 'spironolactone'],
        }
        
        return base_mapping
    
    def _build_prefix_mapping(self) -> Dict[str, List[str]]:
        """构建前缀映射"""
        return {
            'I': ['aspirin', 'lisinopril', 'atorvastatin', 'metoprolol', 'amlodipine', 'furosemide', 'clopidogrel', 'warfarin', 'spironolactone', 'carvedilol', 'losartan', 'hydrochlorothiazide', 'apixaban', 'valsartan', 'enalapril', 'nitroglycerin', 'ramipril', 'amiodarone', 'diltiazem', 'rivaroxaban', 'sacubitril', 'bumetanide', 'digoxin', 'ticagrelor'],
            'E': ['metformin', 'insulin', 'levothyroxine', 'atorvastatin', 'glipizide', 'sitagliptin', 'empagliflozin', 'rosuvastatin', 'potassium_chloride', 'normal_saline', 'calcitriol', 'semaglutide', 'glimepiride', 'jardiance'],
            'J': ['albuterol', 'prednisone', 'azithromycin', 'fluticasone', 'tiotropium', 'ipratropium', 'salmeterol', 'montelukast', 'ceftriaxone', 'levofloxacin', 'umeclidinium', 'budesonide', 'moxifloxacin'],
            'K': ['omeprazole', 'ondansetron', 'docusate', 'pantoprazole', 'metoclopramide', 'famotidine', 'lactulose', 'senna', 'polyethylene_glycol', 'rifaximin', 'esomeprazole', 'mesalamine', 'sucralfate'],
            'N': ['furosemide', 'ciprofloxacin', 'potassium_chloride', 'tamsulosin', 'normal_saline', 'trimethoprim', 'sodium_bicarbonate', 'epoetin', 'sevelamer', 'calcitriol', 'nitrofurantoin'],
            'F': ['sertraline', 'escitalopram', 'haloperidol', 'quetiapine', 'venlafaxine', 'fluoxetine', 'olanzapine', 'lorazepam', 'risperidone', 'buspirone', 'thiamine', 'valproate', 'duloxetine', 'mirtazapine', 'bupropion'],
            'G': ['gabapentin', 'levetiracetam', 'baclofen', 'acetaminophen', 'carbidopa', 'levodopa', 'phenytoin', 'lamotrigine', 'pregabalin', 'donepezil', 'memantine', 'lacosamide'],
            'M': ['acetaminophen', 'ibuprofen', 'methotrexate', 'prednisone', 'alendronate', 'celecoxib', 'cyclobenzaprine', 'gabapentin', 'hydroxychloroquine', 'allopurinol', 'colchicine', 'adalimumab'],
            'D': ['ferrous_sulfate', 'epoetin', 'iron_sucrose', 'vitamin_b12', 'folic_acid'],
            'C': ['ondansetron', 'dexamethasone', 'morphine', 'carboplatin', 'pemetrexed', 'oxycodone', 'fentanyl', 'ketorolac', 'pembrolizumab'],
            'R': ['acetaminophen', 'ondansetron', 'normal_saline', 'gabapentin', 'ketorolac', 'morphine', 'diphenhydromine', 'promethazine', 'metoclopramide', 'hydromorphone'],
            'A': ['vancomycin', 'piperacillin_tazobactam', 'meropenem', 'cefepime', 'azithromycin', 'ceftriaxone', 'metronidazole', 'ampicillin', 'amoxicillin', 'levofloxacin', 'linezolid'],
            'B': ['vancomycin', 'fluconazole', 'acyclovir', 'micafungin', 'trimethoprim', 'caspofungin'],
            'O': ['oxytocin', 'magnesium_sulfate', 'ferrous_sulfate', 'prenatal_vitamins'],
            'S': ['cefazolin', 'acetaminophen', 'morphine', 'ondansetron', 'vancomycin', 'ketorolac'],
            'T': ['normal_saline', 'diphenhydromine', 'epinephrine', 'acetaminophen', 'methylprednisolone'],
            'U': ['remdesivir', 'dexamethasone', 'tocilizumab', 'baricitinib'],
            'Z': ['aspirin', 'clopidogrel', 'atorvastatin', 'insulin', 'metformin', 'warfarin'],
            'Q': ['normal_saline', 'multivitamin'],
            'L': ['prednisone', 'hydrocortisone', 'dexamethasone'],
            'H': ['levothyroxine', 'hydrocortisone'],
            'P': ['normal_saline', 'potassium_chloride', 'multivitamin'],
            'V': ['normal_saline', 'multivitamin'],
        }
    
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
        print("构建突破v6系统索引...")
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
            
            for i, d1 in enumerate(drugs_norm):
                for d2 in drugs_norm[i+1:]:
                    self.drug_cooccurrence[d1][d2] += 1
                    self.drug_cooccurrence[d2][d1] += 1
        
        total = len(train_data)
        self.drug_frequency = {d: c/total for d, c in self.drug_frequency.items()}
        
        print(f"索引构建完成: {len(train_data)} 条训练记录")
    
    def get_drugs_for_diagnosis(self, diagnosis: str) -> List[str]:
        """获取诊断对应的药物"""
        diag_str = str(diagnosis).strip()
        
        if diag_str in self.icd_drugs:
            return self.icd_drugs[diag_str].copy()
        
        for prefix, drugs in self.prefix_drugs.items():
            if diag_str.startswith(prefix):
                return drugs.copy()
        
        return []
    
    def recommend(self, diagnoses: List[str]) -> List[str]:
        """推荐药物"""
        # 1. 直接映射
        direct_drugs = defaultdict(float)
        for i, diag in enumerate(diagnoses):
            drugs = self.get_drugs_for_diagnosis(diag)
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
        for i, (sim, patient_id) in enumerate(similarities[:self.similarity_top_k]):
            if sim > 0.03:
                drugs = self.patient_drugs.get(patient_id, [])
                weight = sim * (1.0 / (i + 1))
                for drug in drugs:
                    patient_drugs[drug] += weight
        
        # 3. 共现药物
        cooccurrence_drugs = defaultdict(float)
        seed_drugs = sorted(direct_drugs.items(), key=lambda x: x[1], reverse=True)[:12]
        for seed_drug, _ in seed_drugs:
            if seed_drug in self.drug_cooccurrence:
                for related, count in self.drug_cooccurrence[seed_drug].items():
                    cooccurrence_drugs[related] += count * 0.025
        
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
                self.direct_weight * direct_norm.get(drug, 0) +
                self.similarity_weight * patient_norm.get(drug, 0) +
                self.cooccurrence_weight * cooc_norm.get(drug, 0) +
                self.frequency_weight * freq_norm.get(drug, 0)
            )
            
            # 多源加成
            sources = sum([
                1 if direct_norm.get(drug, 0) > 0.08 else 0,
                1 if patient_norm.get(drug, 0) > 0.08 else 0,
                1 if cooc_norm.get(drug, 0) > 0.08 else 0
            ])
            
            if sources >= 2:
                score *= 1.35
            if sources >= 3:
                score *= 1.55
            
            fused_scores[drug] = score
        
        # 7. 排序返回
        sorted_drugs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return [drug for drug, score in sorted_drugs if score > self.min_confidence][:self.max_recommendations]
    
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
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, default="real_data_sample/mimic_train.csv")
    parser.add_argument("--test_data", type=str, default="real_data_sample/mimic_test.csv")
    parser.add_argument("--output_file", type=str, default="results/breakthrough_v6_results.json")
    args = parser.parse_args()
    
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data)} 条记录")
    print(f"测试数据: {len(test_data)} 条记录")
    
    system = BreakthroughV6System()
    system.build_index(train_data)
    
    results = system.evaluate(test_data)
    
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n突破v6评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"\nPACE-RAG (MIMIC-IV) F1: 0.4722")
    print(f"差距: {0.4722 - results['macro_f1']:.4f}")

if __name__ == "__main__":
    main()