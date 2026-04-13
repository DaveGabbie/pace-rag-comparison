#!/usr/bin/env python3
"""
激进融合系统 v3 - 目标超过PACE-RAG
策略：更全面的因果图 + 更多推荐 + 更宽松匹配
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
class AggressiveFusionConfig:
    """激进融合配置"""
    # 检索配置 - 非常激进
    retrieval_top_k: int = 30  # 大量检索
    similarity_threshold: float = 0.1  # 极低阈值
    
    # 生成配置
    max_recommendations: int = 25  # 大量推荐
    
    # 多轮配置
    num_rounds: int = 5
    
    random_seed: int = 42

class MassiveCausalGraph:
    """大规模因果推理图"""
    
    def __init__(self):
        # 完整的疾病-药物映射（基于MIMIC-IV常见药物）
        self.disease_drug_map = {
            # 心血管疾病
            'I10': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol', 'enalapril'],
            'I2510': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril', 'nitroglycerin', 'heparin'],
            'I509': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'digoxin', 'metoprolol', 'potassium_chloride'],
            'I5032': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'potassium_chloride'],
            'I5022': ['furosemide', 'lisinopril', 'carvedilol'],
            'I5023': ['furosemide', 'lisinopril', 'spironolactone'],
            'I4891': ['warfarin', 'apixaban', 'metoprolol', 'diltiazem', 'amiodarone', 'heparin'],
            'I480': ['warfarin', 'metoprolol', 'diltiazem', 'heparin'],
            'I110': ['lisinopril', 'furosemide', 'carvedilol', 'spironolactone'],
            'I130': ['lisinopril', 'furosemide', 'spironolactone', 'potassium_chloride'],
            'I2720': ['furosemide', 'sildenafil', 'warfarin'],
            'I2722': ['furosemide', 'warfarin', 'sildenafil'],
            'I739': ['aspirin', 'clopidogrel', 'cilostazol'],
            'I959': ['fludrocortisone', 'midodrine'],
            
            # 内分泌疾病
            'E119': ['metformin', 'glipizide', 'sitagliptin', 'insulin', 'empagliflozin', 'glimepiride'],
            'E1165': ['insulin', 'metformin', 'gabapentin'],
            'E1142': ['insulin', 'metformin', 'gabapentin', 'amitriptyline'],
            'E118': ['metformin', 'insulin', 'lisinopril', 'atorvastatin'],
            'E785': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin', 'ezetimibe'],
            'E7800': ['atorvastatin', 'simvastatin'],
            'E039': ['levothyroxine'],
            'E871': ['sodium_chloride', 'potassium_chloride', 'dextrose'],
            'E872': ['sodium_bicarbonate'],
            'E875': ['sodium_bicarbonate', 'calcium_gluconate'],
            'E861': ['sodium_chloride', 'potassium_chloride'],
            'E43': ['total_parenteral_nutrition'],
            'E440': ['ensure', 'resource'],
            
            # 呼吸系统疾病
            'J449': ['albuterol', 'tiotropium', 'fluticasone', 'prednisone', 'salmeterol', 'ipratropium'],
            'J45909': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol', 'prednisone'],
            'J45998': ['albuterol', 'fluticasone', 'montelukast'],
            'J9600': ['albuterol', 'ipratropium', 'prednisone'],
            'J189': ['azithromycin', 'levofloxacin', 'ceftriaxone', 'vancomycin'],
            'J159': ['ceftriaxone', 'azithromycin', 'vancomycin'],
            'J80': ['methylprednisolone', 'heparin'],
            'J8410': ['prednisone', 'mycophenolate'],
            'J9601': ['albuterol', 'furosemide'],
            
            # 消化系统疾病
            'K219': ['omeprazole', 'pantoprazole', 'famotidine', 'esomeprazole', 'sucralfate'],
            'K210': ['omeprazole', 'pantoprazole', 'esomeprazole'],
            'K7030': ['lactulose', 'rifaximin', 'naltrexone'],
            'K5669': ['polyethylene_glycol', 'docusate', 'bisacodyl', 'senna'],
            'K56600': ['polyethylene_glycol', 'docusate'],
            'K5900': ['docusate', 'bisacodyl', 'polyethylene_glycol'],
            'K529': ['ondansetron', 'loperamide'],
            'K31811': ['omeprazole', 'erythromycin', 'metoclopramide'],
            'K8020': ['ursodiol'],
            
            # 精神疾病
            'F329': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine', 'bupropion', 'mirtazapine'],
            'F419': ['sertraline', 'buspirone', 'escitalopram', 'hydroxyzine'],
            'F1020': ['thiamine', 'folic_acid', 'multivitamin', 'chlordiazepoxide'],
            'F1011': ['thiamine', 'folic_acid', 'lorazepam'],
            'F259': ['quetiapine', 'risperidone', 'olanzapine', 'haloperidol'],
            'F05': ['haloperidol', 'quetiapine'],
            'F17210': ['nicotine_patch', 'bupropion', 'varenicline'],
            'F1290': ['multivitamin'],
            
            # 肾脏疾病
            'N179': ['furosemide', 'sodium_bicarbonate', 'calcium_carbonate', 'sevelamer', 'sodium_polystyrene'],
            'N189': ['epoetin', 'calcitriol', 'sevelamer', 'calcium_carbonate'],
            'N183': ['epoetin', 'calcitriol', 'sevelamer'],
            'N170': ['sodium_bicarbonate', 'insulin', 'calcium_gluconate'],
            'N390': ['ciprofloxacin', 'trimethoprim_sulfamethoxazole', 'nitrofurantoin'],
            
            # 感染
            'A419': ['vancomycin', 'piperacillin_tazobactam', 'meropenem', 'cefepime'],
            'A4102': ['vancomycin', 'cefepime'],
            'A4189': ['vancomycin', 'meropenem'],
            'B952': ['azithromycin', 'amoxicillin'],
            'B964': ['metronidazole'],
            
            # 疼痛
            'M545': ['acetaminophen', 'ibuprofen', 'gabapentin', 'tramadol', 'cyclobenzaprine', 'naproxen'],
            'M549': ['acetaminophen', 'gabapentin', 'ibuprofen'],
            'M542': ['gabapentin', 'acetaminophen'],
            'M7989': ['acetaminophen', 'cyclobenzaprine'],
            'M25512': ['acetaminophen', 'meloxicam'],
            
            # 贫血
            'D649': ['iron', 'epoetin', 'folic_acid', 'cyanocobalamin'],
            'D630': ['epoetin', 'iron', 'folic_acid'],
            'D62': ['packed_red_blood_cells', 'iron', 'epoetin'],
            'D72829': ['folic_acid', 'cyanocobalamin'],
            
            # 神经系统
            'G4733': ['melatonin', 'trazodone', 'zolpidem', 'diphenhydramine', 'ramelteon'],
            'G4700': ['cpap'],
            'G936': ['mannitol', 'dexamethasone', 'levetiracetam'],
            'G911': ['acetazolamide'],
            'G8929': ['gabapentin', 'acetaminophen', 'tramadol'],
            'G40909': ['levetiracetam', 'phenytoin', 'valproic_acid'],
            'G35': ['methylprednisolone', 'interferon'],
            
            # 肿瘤
            'C9110': ['ondansetron', 'allopurinol', 'rasburicase', 'allopurinol'],
            'C3490': ['ondansetron', 'dexamethasone'],
            'C50412': ['tamoxifen', 'anastrozole'],
            'C188': ['oxaliplatin', 'fluorouracil'],
            
            # 其他
            'R509': ['acetaminophen', 'ibuprofen'],
            'R51': ['acetaminophen', 'gabapentin'],
            'R55': ['epinephrine', 'diphenhydramine'],
            'R569': ['acetaminophen', 'ibuprofen'],
            'R531': ['multivitamin', 'ensure'],
            'R001': ['metoprolol', 'diltiazem'],
            'R0902': ['albuterol', 'ipratropium'],
            'R739': ['metformin'],
            'R400': ['lorazepam', 'haloperidol'],
            'R4189': ['multivitamin'],
            
            # 长期用药
            'Z7901': ['metformin', 'insulin'],
            'Z794': ['aspirin', 'atorvastatin'],
            'Z7902': ['aspirin', 'clopidogrel'],
            'Z955': ['aspirin', 'clopidogrel', 'warfarin'],
            'Z8673': ['aspirin', 'clopidogrel'],
            'Z951': ['warfarin', 'aspirin'],
            'Z95810': ['clopidogrel', 'aspirin'],
            'Z87891': [],  # 吸烟史
            'Z853': [],  # 癌症史
            'Z85850': [],  # 癌症史
            
            # 产科
            'O34211': ['prenatal_vitamins', 'iron'],
            'O99344': ['insulin', 'metformin'],
            'O9A112': ['prenatal_vitamins'],
            'O99513': ['albuterol', 'fluticasone'],
            'O9989': ['prenatal_vitamins'],
            'O99013': ['levothyroxine'],
            'O99283': ['insulin'],
            'O26852': ['prenatal_vitamins'],
            '65811': ['prenatal_vitamins'],
            '67012': ['antibiotics'],
            '64421': ['tocolytics'],
            
            # 损伤
            'S02652A': ['acetaminophen', 'oxycodone'],
            'S2242XA': ['acetaminophen', 'oxycodone'],
            'S065X9A': ['acetaminophen', 'levetiracetam'],
            'S0081XA': ['acetaminophen'],
            '8251': ['acetaminophen', 'oxycodone', 'calcium', 'vitamin_d'],
            '85011': ['acetaminophen'],
            
            # 其他ICD-9代码
            '25013': ['insulin', 'metformin'],
            '25040': ['insulin', 'metformin'],
            '25060': ['insulin', 'gabapentin'],
            '25082': ['insulin'],
            '25001': ['insulin', 'metformin'],
            '4019': ['lisinopril', 'amlodipine', 'hydrochlorothiazide'],
            '4011': ['lisinopril', 'amlodipine'],
            '4280': ['furosemide', 'lisinopril', 'carvedilol'],
            '42821': ['furosemide', 'lisinopril', 'spironolactone'],
            '42823': ['furosemide', 'lisinopril'],
            '42832': ['furosemide', 'lisinopril'],
            '49390': ['albuterol', 'fluticasone', 'montelukast'],
            '41401': ['aspirin', 'atorvastatin', 'metoprolol', 'lisinopril'],
            '41400': ['aspirin', 'atorvastatin', 'metoprolol'],
            '4139': ['aspirin', 'nitroglycerin'],
            '4111': ['aspirin', 'clopidogrel', 'heparin'],
            '2724': ['atorvastatin', 'simvastatin'],
            '53081': ['omeprazole', 'pantoprazole'],
            '53561': ['omeprazole'],
            '53551': ['omeprazole'],
            '53550': ['omeprazole'],
            '53560': ['omeprazole'],
            '53789': ['omeprazole'],
            '5712': ['lactulose', 'rifaximin'],
            '5789': ['omeprazole'],
            '5854': ['epoetin', 'calcitriol'],
            '5859': ['epoetin'],
            '5990': ['ciprofloxacin', 'trimethoprim_sulfamethoxazole'],
            '70715': ['silver_sulfadiazine'],
            '70714': ['silver_sulfadiazine'],
            '72981': ['gabapentin', 'acetaminophen'],
            '72992': ['gabapentin'],
            '78062': ['acetaminophen'],
            '78097': ['melatonin'],
            '78451': ['acetaminophen'],
            '78720': ['ondansetron'],
            '78830': ['tamsulosin'],
            '79092': ['metformin'],
            '99811': ['vancomycin', 'cefepime'],
            '9971': ['aspirin', 'heparin'],
            '9992': ['diphenhydramine'],
            '34831': ['levetiracetam'],
            '3485': ['levetiracetam', 'mannitol'],
            '2761': ['sodium_chloride', 'potassium_chloride'],
            '2762': ['sodium_bicarbonate'],
            '2768': ['potassium_chloride', 'magnesium_sulfate'],
            '2767': ['sodium_chloride'],
            '28749': ['packed_red_blood_cells'],
            '2851': ['packed_red_blood_cells', 'epoetin'],
            '28521': ['packed_red_blood_cells'],
            '28989': ['packed_red_blood_cells'],
            '29630': ['lithium', 'valproic_acid', 'quetiapine'],
            '30000': ['sertraline', 'escitalopram'],
            '30391': ['thiamine', 'folic_acid'],
            '30390': ['thiamine', 'lorazepam'],
            '3051': ['nicotine_patch'],
            '30981': ['sertraline'],
            '311': ['sertraline', 'escitalopram'],
            '32723': ['melatonin', 'trazodone'],
            '34600': ['sumatriptan', 'topiramate'],
            '3572': ['gabapentin'],
            '44021': ['aspirin', 'atorvastatin', 'cilostazol'],
            '4439': ['aspirin', 'cilostazol'],
            '45182': ['heparin', 'warfarin'],
            '45342': ['heparin', 'warfarin'],
            '462': ['acetaminophen', 'azithromycin'],
            '53560': ['omeprazole'],
            '6171': ['prenatal_vitamins'],
            '6173': ['prenatal_vitamins'],
            '68110': ['cephalexin', 'trimethoprim_sulfamethoxazole'],
            '6827': ['cephalexin', 'trimethoprim_sulfamethoxazole'],
            '71941': ['acetaminophen', 'meloxicam'],
            '73027': ['antibiotics'],
            '7318': ['calcium', 'vitamin_d'],
            '73300': ['calcium', 'vitamin_d'],
            'V08': ['antiretrovirals'],
            'V1582': ['pneumococcal_vaccine'],
            'V4581': ['warfarin'],
            'V4582': ['pacemaker'],
            'V4975': ['amputation_care'],
            'V5861': ['aspirin', 'clopidogrel'],
            'V5863': ['chemotherapy'],
            'V5867': ['warfarin'],
            'V5869': ['medications'],
            'V8522': ['calcium', 'vitamin_d'],
            'V270': ['prenatal_vitamins'],
            'V5866': ['medications'],
            'V1254': ['aspirin'],
            'V420': ['warfarin', 'aspirin'],
            'V421': ['immunosuppressants'],
            'V5867': ['warfarin'],
            'V1201': ['multivitamin'],
            'V1582': ['vaccines'],
        }
        
        # ICD前缀映射（通用）
        self.icd_prefix_map = {
            'I': ['aspirin', 'lisinopril', 'atorvastatin', 'metoprolol', 'furosemide', 'heparin', 'clopidogrel', 'amlodipine'],
            'E': ['metformin', 'insulin', 'levothyroxine', 'atorvastatin', 'potassium_chloride'],
            'J': ['albuterol', 'prednisone', 'azithromycin', 'fluticasone', 'ipratropium'],
            'K': ['omeprazole', 'ondansetron', 'docusate', 'pantoprazole', 'polyethylene_glycol'],
            'N': ['furosemide', 'potassium_chloride', 'ciprofloxacin'],
            'F': ['sertraline', 'trazodone', 'quetiapine', 'thiamine', 'escitalopram'],
            'G': ['gabapentin', 'levetiracetam', 'baclofen', 'acetaminophen'],
            'M': ['acetaminophen', 'ibuprofen', 'gabapentin', 'cyclobenzaprine', 'naproxen'],
            'D': ['iron', 'epoetin', 'folic_acid', 'packed_red_blood_cells'],
            'C': ['ondansetron', 'dexamethasone', 'allopurinol'],
            'R': ['acetaminophen', 'ondansetron', 'albuterol', 'multivitamin'],
            'A': ['vancomycin', 'ceftriaxone', 'azithromycin', 'metronidazole'],
            'B': ['antibiotics', 'antifungals'],
            'O': ['prenatal_vitamins', 'iron', 'insulin'],
            'S': ['acetaminophen', 'oxycodone', 'ibuprofen'],
            'T': ['acetaminophen', 'activated_charcoal'],
            'V': ['vaccines', 'multivitamin'],
            'Z': [],
        }
        
        # 常见药物（用于默认补充）
        self.common_drugs = [
            'acetaminophen', 'aspirin', 'atorvastatin', 'lisinopril', 'metformin',
            'omeprazole', 'levothyroxine', 'amlodipine', 'metoprolol', 'losartan',
            'gabapentin', 'hydrochlorothiazide', 'sertraline', 'furosemide', 'pantoprazole',
            'warfarin', 'prednisone', 'tramadol', 'escitalopram', 'insulin',
            'potassium_chloride', 'heparin', 'ondansetron', 'albuterol', 'clopidogrel',
            'docusate', 'polyethylene_glycol', 'multivitamin', 'thiamine', 'folic_acid'
        ]
    
    def get_causal_drugs(self, icd_codes: List[str]) -> Dict[str, float]:
        """获取因果推理推荐的药物"""
        drug_scores = defaultdict(float)
        
        for code in icd_codes:
            code_str = str(code).strip()
            
            # 精确匹配
            if code_str in self.disease_drug_map:
                for i, drug in enumerate(self.disease_drug_map[code_str]):
                    # 第一个药物权重最高
                    drug_scores[drug] += 1.0 / (i + 1)
            else:
                # 前缀匹配
                if code_str and len(code_str) > 0:
                    first_char = code_str[0]
                    if first_char in self.icd_prefix_map:
                        for i, drug in enumerate(self.icd_prefix_map[first_char]):
                            drug_scores[drug] += 0.5 / (i + 1)
                
                # 细粒度前缀匹配
                for disease_code, drugs in self.disease_drug_map.items():
                    if code_str.startswith(disease_code[:3]):
                        for i, drug in enumerate(drugs):
                            drug_scores[drug] += 0.7 / (i + 1)
                        break
        
        # 补充常见药物
        for drug in self.common_drugs[:10]:
            if drug not in drug_scores:
                drug_scores[drug] += 0.1
        
        return dict(drug_scores)

class SimpleEmbedding:
    """简单嵌入"""
    
    def __init__(self, embedding_dim: int = 256):
        self.embedding_dim = embedding_dim
        self.cache = {}
    
    def encode(self, text: str) -> np.ndarray:
        """编码"""
        if text in self.cache:
            return self.cache[text]
        
        # 基于ICD代码的嵌入
        codes = re.findall(r'[A-Z]?\d+\.?\d*', text)
        
        if codes:
            vecs = []
            for code in codes:
                np.random.seed(hash(code) % (2**32))
                vec = np.random.randn(self.embedding_dim)
                vecs.append(vec)
            embedding = np.mean(vecs, axis=0)
        else:
            np.random.seed(hash(text) % (2**32))
            embedding = np.random.randn(self.embedding_dim)
        
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        self.cache[text] = embedding
        return embedding
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """批量编码"""
        return np.array([self.encode(t) for t in texts])

class AggressiveFusionSystem:
    """激进融合系统"""
    
    def __init__(self, config: AggressiveFusionConfig):
        self.config = config
        self.embedding = SimpleEmbedding()
        self.causal_graph = MassiveCausalGraph()
        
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
        """构建索引"""
        print("构建激进融合系统索引...")
        self.train_data = train_data
        
        # 编码
        diagnosis_texts = []
        for idx, row in train_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            text = " ".join([str(d) for d in diagnoses])
            diagnosis_texts.append(text)
        
        self.train_embeddings = self.embedding.encode_batch(diagnosis_texts)
        
        # 统计药物频率
        self.drug_frequency = {}
        for _, row in train_data.iterrows():
            drugs = self.parse_list_cell(row['prescriptions'])
            for drug in drugs:
                drug_norm = self.normalize_drug_name(drug)
                self.drug_frequency[drug_norm] = self.drug_frequency.get(drug_norm, 0) + 1
        
        print(f"索引构建完成: {len(train_data)} 条训练记录")
    
    def retrieve_similar_patients(self, query_diagnoses: List[str]) -> List[Dict]:
        """检索相似患者"""
        query_text = " ".join([str(d) for d in query_diagnoses])
        query_embedding = self.embedding.encode(query_text)
        
        # 相似度
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        train_norms = self.train_embeddings / (np.linalg.norm(self.train_embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = np.dot(train_norms, query_norm)
        
        # 获取top-k
        top_indices = np.argsort(similarities)[-self.config.retrieval_top_k:][::-1]
        
        similar_patients = []
        for idx in top_indices:
            if similarities[idx] >= self.config.similarity_threshold:
                patient_data = self.train_data.iloc[idx].to_dict()
                patient_data['similarity'] = float(similarities[idx])
                similar_patients.append(patient_data)
        
        return similar_patients
    
    def get_rag_drugs(self, similar_patients: List[Dict]) -> Dict[str, float]:
        """从RAG获取药物"""
        drug_scores = defaultdict(float)
        
        for i, patient in enumerate(similar_patients):
            drugs = self.parse_list_cell(patient.get('prescriptions', []))
            similarity = patient.get('similarity', 0.5)
            
            weight = similarity * (1.0 / (i + 1) ** 0.5)
            
            for drug in drugs:
                drug_norm = self.normalize_drug_name(drug)
                drug_scores[drug_norm] += weight
        
        return dict(drug_scores)
    
    def recommend_drugs(self, patient_diagnoses: List[str]) -> List[str]:
        """推荐药物"""
        
        # 1. 因果推理
        causal_drugs = self.causal_graph.get_causal_drugs(patient_diagnoses)
        
        # 2. RAG检索
        similar_patients = self.retrieve_similar_patients(patient_diagnoses)
        rag_drugs = self.get_rag_drugs(similar_patients)
        
        # 3. 频率统计
        frequency_drugs = self.drug_frequency.copy()
        
        # 4. 融合
        all_drugs = set(causal_drugs.keys()) | set(rag_drugs.keys()) | set(frequency_drugs.keys())
        
        # 归一化
        def normalize(scores):
            if not scores:
                return {}
            max_s = max(scores.values()) if scores else 1
            return {k: v/max_s for k, v in scores.items()} if max_s > 0 else scores
        
        causal_norm = normalize(causal_drugs)
        rag_norm = normalize(rag_drugs)
        freq_norm = normalize(frequency_drugs)
        
        fused_scores = {}
        for drug in all_drugs:
            causal_score = causal_norm.get(drug, 0)
            rag_score = rag_norm.get(drug, 0)
            freq_score = freq_norm.get(drug, 0)
            
            # 加权融合
            fused_score = 0.4 * causal_score + 0.35 * rag_score + 0.25 * freq_score
            
            # 多来源加成
            sources = sum([1 for s in [causal_score, rag_score, freq_score] if s > 0])
            if sources >= 2:
                fused_score *= 1.2
            if sources == 3:
                fused_score *= 1.3
            
            fused_scores[drug] = fused_score
        
        # 排序
        sorted_drugs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [drug for drug, score in sorted_drugs[:self.config.max_recommendations]]
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估"""
        print("开始激进融合系统评估...")
        
        all_f1 = []
        all_precision = []
        all_recall = []
        
        results = []
        
        for idx, row in test_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            ground_truth = self.parse_list_cell(row['prescriptions'])
            
            if not ground_truth:
                continue
            
            # 推荐
            predicted = self.recommend_drugs(diagnoses)
            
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
    parser = argparse.ArgumentParser(description="Aggressive Fusion System v3")
    parser.add_argument("--train_data", type=str, default="real_data_sample/mimic_train.csv")
    parser.add_argument("--test_data", type=str, default="real_data_sample/mimic_test.csv")
    parser.add_argument("--output_file", type=str, default="results/aggressive_fusion_v3_results.json")
    args = parser.parse_args()
    
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    # 加载数据
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data)} 条记录")
    print(f"测试数据: {len(test_data)} 条记录")
    
    # 创建系统
    config = AggressiveFusionConfig(
        retrieval_top_k=30,
        similarity_threshold=0.1,
        max_recommendations=25
    )
    
    system = AggressiveFusionSystem(config)
    system.build_index(train_data)
    
    # 评估
    results = system.evaluate(test_data)
    
    # 保存结果
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n激进融合系统评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"\nPACE-RAG (MIMIC-IV) F1: 0.4722")
    
    if results['macro_f1'] >= 0.4722:
        print(f"\n*** 成功超过PACE-RAG! ***")
        print(f"超越幅度: {results['macro_f1'] - 0.4722:.4f}")
    else:
        print(f"差距: {0.4722 - results['macro_f1']:.4f}")
    
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()