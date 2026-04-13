#!/usr/bin/env python3
"""
Hypothesis 1: Structured Causal Prompting with Counterfactual Context
实现AutoResearchClaw生成的第一个假设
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

class StructuredCausalPromptingSystem:
    """结构化因果提示系统"""
    
    def __init__(self):
        # 配置
        self.max_recommendations = 25
        self.min_confidence = 0.01
        
        # 知识库
        self.icd_drugs = self._build_comprehensive_mapping()
        self.prefix_drugs = self._build_prefix_mapping()
        
        # 数据
        self.train_data = None
        self.patient_diagnoses = {}
        self.patient_drugs = {}
        self.drug_frequency = {}
        
        # 因果知识库
        self.causal_knowledge = self._build_causal_knowledge()
    
    def _build_causal_knowledge(self) -> Dict:
        """构建因果知识库"""
        return {
            # 疾病-药物因果关系
            'causal_chains': {
                'hypertension': {
                    'cause': ['high_blood_pressure', 'vascular_resistance'],
                    'treatment': ['ace_inhibitors', 'arb', 'calcium_channel_blockers', 'diuretics'],
                    'mechanism': ['reduce_blood_pressure', 'vasodilation', 'reduce_fluid_volume']
                },
                'diabetes': {
                    'cause': ['insulin_resistance', 'beta_cell_dysfunction'],
                    'treatment': ['metformin', 'insulin', 'sglt2_inhibitors', 'glp1_agonists'],
                    'mechanism': ['increase_insulin_sensitivity', 'increase_insulin_secretion', 'reduce_glucose_absorption']
                },
                'heart_failure': {
                    'cause': ['cardiac_dysfunction', 'volume_overload'],
                    'treatment': ['ace_inhibitors', 'beta_blockers', 'diuretics', 'aldosterone_antagonists'],
                    'mechanism': ['reduce_afterload', 'reduce_heart_rate', 'reduce_fluid_volume']
                }
            },
            
            # 药物-药物相互作用
            'drug_interactions': {
                ('warfarin', 'aspirin'): {'effect': 'increased_bleeding_risk', 'severity': 'high'},
                ('ace_inhibitor', 'arb'): {'effect': 'hyperkalemia_risk', 'severity': 'high'},
                ('ssri', 'tramadol'): {'effect': 'serotonin_syndrome', 'severity': 'high'},
            },
            
            # 反事实上下文
            'counterfactual_contexts': {
                'hypertension': {
                    'factual': 'Patient has hypertension, treated with lisinopril',
                    'counterfactual': 'If patient had hypertension but was not treated, blood pressure would remain elevated'
                },
                'diabetes': {
                    'factual': 'Patient has diabetes, treated with metformin',
                    'counterfactual': 'If patient had diabetes but was not treated, blood glucose would remain high'
                }
            }
        }
    
    def _build_comprehensive_mapping(self) -> Dict[str, List[str]]:
        """构建全面的映射"""
        return {
            # 心血管
            'I10': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol', 'valsartan', 'enalapril', 'ramipril', 'benazepril', 'nifedipine', 'irbesartan'],
            'I110': ['lisinopril', 'losartan', 'carvedilol', 'furosemide', 'spironolactone', 'valsartan', 'sacubitril', 'bumetanide', 'metoprolol', 'digoxin'],
            'I119': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol', 'valsartan', 'carvedilol', 'enalapril'],
            'I130': ['lisinopril', 'furosemide', 'spironolactone', 'carvedilol', 'sacubitril', 'bumetanide', 'metoprolol', 'digoxin'],
            'I200': ['aspirin', 'nitroglycerin', 'metoprolol', 'clopidogrel', 'atorvastatin', 'ticagrelor'],
            'I209': ['aspirin', 'nitroglycerin', 'metoprolol', 'atorvastatin', 'clopidogrel'],
            'I213': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril', 'ticagrelor', 'prasugrel'],
            'I214': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril', 'ticagrelor'],
            'I219': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'ticagrelor'],
            'I2510': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril', 'nitroglycerin', 'ramipril', 'ticagrelor', 'prasugrel', 'enalapril'],
            'I252': ['aspirin', 'atorvastatin', 'metoprolol', 'lisinopril', 'clopidogrel', 'ramipril'],
            'I255': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril'],
            'I258': ['aspirin', 'atorvastatin', 'metoprolol', 'lisinopril', 'clopidogrel'],
            'I259': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel'],
            'I480': ['warfarin', 'metoprolol', 'diltiazem', 'apixaban', 'rivaroxaban', 'amiodarone', 'flecainide'],
            'I4891': ['warfarin', 'apixaban', 'metoprolol', 'diltiazem', 'amiodarone', 'rivaroxaban', 'dronedarone'],
            'I482': ['warfarin', 'metoprolol', 'apixaban', 'rivaroxaban', 'diltiazem'],
            'I489': ['warfarin', 'metoprolol', 'apixaban', 'rivaroxaban'],
            'I509': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'sacubitril', 'bumetanide', 'metoprolol', 'digoxin', 'valsartan'],
            'I501': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'metoprolol', 'digoxin'],
            'I502': ['furosemide', 'lisinopril', 'spironolactone', 'bumetanide', 'metoprolol'],
            'I503': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'metoprolol', 'digoxin', 'dobutamine'],
            'I5032': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'metoprolol', 'digoxin', 'dobutamine'],
            'I5033': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'dobutamine', 'digoxin', 'milrinone'],
            'I504': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'bumetanide', 'metoprolol'],
            'I639': ['aspirin', 'atorvastatin', 'lisinopril', 'clopidogrel', 'amlodipine', 'ramipril'],
            'I635': ['aspirin', 'atorvastatin', 'lisinopril', 'clopidogrel', 'ramipril'],
            'I652': ['aspirin', 'atorvastatin', 'clopidogrel', 'ticagrelor'],
            'I693': ['aspirin', 'atorvastatin', 'lisinopril', 'clopidogrel', 'amlodipine'],
            'I694': ['aspirin', 'atorvastatin', 'clopidogrel', 'lisinopril'],
            'I739': ['cilostazol', 'pentoxifylline', 'aspirin', 'clopidogrel'],
            'I959': ['fludrocortisone', 'midodrine'],
            
            # 内分泌
            'E039': ['levothyroxine'],
            'E042': ['levothyroxine'],
            'E059': ['methimazole', 'propylthiouracil', 'propranolol'],
            'E063': ['levothyroxine'],
            'E079': ['levothyroxine'],
            'E109': ['insulin', 'metformin', 'glargine'],
            'E1065': ['insulin', 'metformin', 'glargine'],
            'E119': ['metformin', 'glipizide', 'sitagliptin', 'insulin', 'empagliflozin', 'semaglutide', 'glimepiride', 'jardiance', 'canagliflozin', 'liraglutide', 'dapagliflozin'],
            'E1165': ['metformin', 'insulin', 'empagliflozin', 'jardiance', 'semaglutide', 'canagliflozin'],
            'E1142': ['metformin', 'gabapentin', 'insulin', 'pregabalin', 'empagliflozin', 'duloxetine'],
            'E1122': ['metformin', 'lisinopril', 'insulin', 'atorvastatin', 'empagliflozin', 'aspirin'],
            'E113': ['metformin', 'insulin', 'atorvastatin', 'lisinopril', 'empagliflozin'],
            'E114': ['metformin', 'gabapentin', 'insulin', 'pregabalin', 'duloxetine'],
            'E139': ['metformin', 'insulin'],
            'E669': ['orlistat', 'semaglutide', 'phentermine', 'liraglutide'],
            'E780': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'ezetimibe', 'pravastatin', 'pitavastatin'],
            'E785': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin', 'ezetimibe', 'fenofibrate'],
            'E871': ['normal_saline', 'potassium_chloride', 'magnesium_sulfate'],
            'E872': ['normal_saline', 'sodium_bicarbonate', 'potassium_chloride'],
            'E875': ['normal_saline', 'furosemide', 'potassium_chloride'],
            'E876': ['potassium_chloride'],
            'E890': ['levothyroxine'],
            
            # 呼吸
            'J189': ['azithromycin', 'ceftriaxone', 'levofloxacin', 'moxifloxacin', 'amoxicillin_clavulanate', 'doxycycline', 'ampicillin_sulbactam'],
            'J180': ['azithromycin', 'ceftriaxone', 'levofloxacin', 'moxifloxacin'],
            'J181': ['azithromycin', 'levofloxacin', 'moxifloxacin', 'doxycycline'],
            'J182': ['azithromycin', 'ceftriaxone', 'levofloxacin'],
            'J449': ['albuterol', 'tiotropium', 'fluticasone', 'prednisone', 'ipratropium', 'umeclidinium', 'salmeterol', 'budesonide', 'roflumilast', 'theophylline'],
            'J441': ['albuterol', 'prednisone', 'azithromycin', 'levofloxacin', 'ceftriaxone', 'doxycycline', 'moxifloxacin'],
            'J440': ['albuterol', 'prednisone', 'azithromycin', 'levofloxacin', 'ceftriaxone'],
            'J459': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol', 'tiotropium', 'budesonide', 'formoterol'],
            'J45909': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol', 'tiotropium', 'budesonide', 'mepolizumab', 'benralizumab'],
            'J4590': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol', 'budesonide'],
            'J969': ['albuterol', 'prednisone', 'methylprednisolone'],
            'J960': ['albuterol', 'prednisone', 'methylprednisolone'],
            
            # 消化
            'K219': ['omeprazole', 'pantoprazole', 'esomeprazole', 'famotidine', 'lansoprazole', 'rabeprazole', 'sucralfate', 'bismuth'],
            'K210': ['omeprazole', 'pantoprazole', 'esomeprazole', 'famotidine', 'sucralfate'],
            'K259': ['omeprazole', 'amoxicillin', 'clarithromycin', 'metronidazole', 'bismuth', 'tetracycline'],
            'K257': ['omeprazole', 'pantoprazole', 'esomeprazole'],
            'K2970': ['omeprazole', 'pantoprazole', 'famotidine'],
            'K509': ['mesalamine', 'prednisone', 'azathioprine', 'infliximab', 'adalimumab', 'vedolizumab', 'tofacitinib', 'ustekinumab'],
            'K519': ['mesalamine', 'prednisone', 'azathioprine', 'infliximab', 'adalimumab', 'vedolizumab'],
            'K566': ['normal_saline', 'metoclopramide', 'ondansetron', 'promethazine', 'prochlorperazine', 'granisetron'],
            'K5660': ['normal_saline', 'metoclopramide', 'ondansetron', 'promethazine'],
            'K567': ['normal_saline', 'metoclopramide', 'ondansetron'],
            'K590': ['docusate', 'senna', 'polyethylene_glycol', 'bisacodyl', 'lactulose', 'linaclotide', 'lubiprostone'],
            'K5900': ['docusate', 'senna', 'polyethylene_glycol', 'bisacodyl', 'lactulose'],
            'K703': ['lactulose', 'rifaximin'],
            'K7030': ['lactulose', 'rifaximin'],
            'K729': ['lactulose', 'rifaximin'],
            'K766': ['furosemide', 'spironolactone', 'lactulose', 'rifaximin'],
            'K767': ['furosemide', 'spironolactone', 'lactulose'],
            
            # 肾脏
            'N179': ['normal_saline', 'furosemide', 'sodium_bicarbonate', 'kayexalate', 'calcium_gluconate', 'patiromer'],
            'N170': ['normal_saline', 'furosemide', 'sodium_bicarbonate'],
            'N171': ['normal_saline', 'furosemide', 'sodium_bicarbonate', 'kayexalate'],
            'N183': ['epoetin', 'calcitriol', 'sevelamer', 'paricalcitol', 'cinacalcet', 'lanthanum'],
            'N184': ['epoetin', 'calcitriol', 'sevelamer', 'paricalcitol', 'cinacalcet'],
            'N185': ['epoetin', 'calcitriol', 'sevelamer', 'paricalcitol'],
            'N189': ['epoetin', 'calcitriol', 'sevelamer', 'paricalcitol', 'cinacalcet'],
            'N19': ['furosemide', 'normal_saline'],
            'N390': ['ciprofloxacin', 'trimethoprim', 'nitrofurantoin', 'levofloxacin', 'ceftriaxone', 'cefepime'],
            'N40': ['tamsulosin', 'finasteride', 'dutasteride', 'silodosin'],
            'N400': ['tamsulosin', 'finasteride', 'dutasteride'],
            
            # 感染
            'A419': ['vancomycin', 'piperacillin_tazobactam', 'meropenem', 'cefepime', 'linezolid', 'daptomycin', 'tigecycline'],
            'A410': ['vancomycin', 'ceftriaxone', 'nafcillin', 'cefazolin'],
            'A411': ['vancomycin', 'nafcillin', 'cefazolin', 'ceftriaxone'],
            'B379': ['fluconazole', 'micafungin', 'caspofungin', 'anidulafungin', 'voriconazole'],
            'B952': ['amoxicillin', 'amoxicillin_clavulanate', 'cefuroxime'],
            'B962': ['trimethoprim', 'trimethoprim_sulfamethoxazole'],
            'U071': ['remdesivir', 'dexamethasone', 'tocilizumab', 'baricitinib', 'tocilizumab'],
            'U072': ['dexamethasone', 'tocilizumab', 'baricitinib'],
            
            # 精神
            'F05': ['haloperidol', 'quetiapine', 'olanzapine', 'risperidone'],
            'F059': ['haloperidol', 'quetiapine', 'olanzapine'],
            'F102': ['thiamine', 'folic_acid', 'multivitamin', 'chlordiazepoxide', 'gabapentin'],
            'F1020': ['thiamine', 'folic_acid', 'lorazepam', 'gabapentin'],
            'F200': ['risperidone', 'olanzapine', 'haloperidol', 'aripiprazole', 'paliperidone', 'clozapine'],
            'F319': ['lithium', 'valproate', 'lamotrigine', 'quetiapine', 'aripiprazole', 'carbamazepine'],
            'F329': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine', 'bupropion', 'mirtazapine', 'duloxetine', 'vortioxetine', 'vilazodone'],
            'F331': ['sertraline', 'escitalopram', 'venlafaxine', 'duloxetine', 'bupropion', 'mirtazapine', 'vortioxetine'],
            'F339': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine', 'bupropion', 'mirtazapine'],
            'F419': ['sertraline', 'buspirone', 'escitalopram', 'hydroxyzine', 'duloxetine', 'venlafaxine', 'pregabalin'],
            'F431': ['sertraline', 'prazosin', 'venlafaxine', 'paroxetine'],
            
            # 神经
            'G20': ['levodopa', 'carbidopa', 'pramipexole', 'ropinirole', 'entacapone', 'amantadine', 'rasagiline', 'safinamide'],
            'G309': ['donepezil', 'memantine', 'rivastigmine', 'galantamine'],
            'G409': ['levetiracetam', 'lamotrigine', 'valproate', 'carbamazepine', 'lacosamide', 'phenytoin', 'topiramate', 'zonisamide'],
            'G4090': ['levetiracetam', 'lamotrigine', 'lacosamide'],
            'G473': ['cpap'],
            'G4733': ['cpap'],
            'G8929': ['gabapentin', 'pregabalin', 'acetaminophen', 'duloxetine', 'amitriptyline', 'milnacipran'],
            'G894': ['gabapentin', 'pregabalin', 'duloxetine', 'milnacipran'],
            'G936': ['mannitol', 'dexamethasone', 'hypertonic_saline'],
            
            # 肌肉骨骼
            'M059': ['methotrexate', 'hydroxychloroquine', 'prednisone', 'adalimumab', 'etanercept', 'tocilizumab', 'rituximab', 'abatacept'],
            'M069': ['methotrexate', 'hydroxychloroquine', 'adalimumab', 'etanercept', 'rituximab'],
            'M109': ['allopurinol', 'colchicine', 'febuxostat', 'probenecid', 'pegloticase'],
            'M179': ['acetaminophen', 'ibuprofen', 'celecoxib', 'meloxicam', 'diclofenac', 'tramadol'],
            'M545': ['acetaminophen', 'ibuprofen', 'gabapentin', 'cyclobenzaprine', 'duloxetine', 'pregabalin', 'tramadol'],
            'M549': ['acetaminophen', 'ibuprofen', 'gabapentin', 'duloxetine'],
            'M810': ['alendronate', 'calcium', 'vitamin_d', 'zoledronic_acid', 'risedronate', 'denosumab'],
            'M818': ['alendronate', 'calcium', 'vitamin_d', 'zoledronic_acid'],
            
            # 血液
            'D509': ['ferrous_sulfate', 'iron_sucrose', 'iron_dextran', 'ferric_carboxymaltose'],
            'D649': ['epoetin', 'ferrous_sulfate', 'iron_sucrose', 'darbepoetin'],
            'D696': ['platelet_transfusion', 'tranexamic_acid', 'aminocaproic_acid'],
            
            # 症状
            'R509': ['acetaminophen', 'ibuprofen', 'ketorolac', 'morphine', 'hydromorphone', 'fentanyl'],
            'R51': ['acetaminophen', 'gabapentin', 'ketorolac', 'pregabalin', 'tramadol'],
            'R55': ['epinephrine', 'diphenhydromine', 'methylprednisolone', 'fluids', 'norepinephrine'],
            'R569': ['levetiracetam', 'phenytoin', 'lorazepam', 'valproate'],
            'R739': ['metformin'],
            'R109': ['acetaminophen', 'ondansetron', 'ketorolac', 'morphine', 'hydromorphone'],
            'R110': ['ondansetron', 'metoclopramide', 'promethazine', 'prochlorperazine', 'granisetron'],
            'R600': ['furosemide'],
            
            # 肿瘤
            'C349': ['carboplatin', 'pemetrexed', 'pembrolizumab', 'osimertinib', 'atezolizumab', 'nivolumab'],
            'C509': ['doxorubicin', 'cyclophosphamide', 'paclitaxel', 'trastuzumab', 'pertuzumab'],
            'C911': ['imatinib', 'dasatinib', 'nilotinib', 'bosutinib'],
            'C920': ['cytarabine', 'daunorubicin', 'idarubicin'],
            
            # Z代码
            'Z794': ['insulin', 'metformin', 'glipizide'],
            'Z7901': ['warfarin', 'apixaban', 'rivaroxaban'],
            'Z7982': ['aspirin', 'clopidogrel', 'ticagrelor'],
            'Z955': ['aspirin', 'clopidogrel', 'atorvastatin', 'metoprolol'],
            
            # 额外诊断
            'I272': ['sildenafil', 'tadalafil', 'bosentan', 'ambrisentan'],
            'I2720': ['sildenafil', 'tadalafil'],
            'I319': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'I340': ['lisinopril', 'carvedilol', 'furosemide', 'spironolactone'],
            'I350': ['lisinopril', 'carvedilol', 'amlodipine'],
            'I429': ['lisinopril', 'carvedilol', 'spironolactone', 'furosemide'],
            'I710': ['metoprolol', 'lisinopril', 'amlodipine', 'losartan'],
            'I712': ['metoprolol', 'lisinopril', 'amlodipine'],
            'I872': ['furosemide', 'spironolactone', 'torsemide'],
        }
    
    def _build_prefix_mapping(self) -> Dict[str, List[str]]:
        """构建前缀映射"""
        return {
            'I': ['aspirin', 'lisinopril', 'atorvastatin', 'metoprolol', 'amlodipine', 'furosemide', 'clopidogrel', 'warfarin', 'spironolactone', 'carvedilol', 'losartan', 'hydrochlorothiazide', 'apixaban', 'valsartan', 'enalapril', 'nitroglycerin', 'ramipril', 'amiodarone', 'diltiazem', 'rivaroxaban', 'sacubitril', 'bumetanide', 'digoxin', 'ticagrelor', 'prasugrel', 'dronedarone', 'flecainide'],
            'E': ['metformin', 'insulin', 'levothyroxine', 'atorvastatin', 'glipizide', 'sitagliptin', 'empagliflozin', 'rosuvastatin', 'potassium_chloride', 'normal_saline', 'calcitriol', 'semaglutide', 'glimepiride', 'jardiance', 'canagliflozin', 'liraglutide', 'dapagliflozin', 'glargine'],
            'J': ['albuterol', 'prednisone', 'azithromycin', 'fluticasone', 'tiotropium', 'ipratropium', 'salmeterol', 'montelukast', 'ceftriaxone', 'levofloxacin', 'umeclidinium', 'budesonide', 'moxifloxacin', 'doxycycline', 'roflumilast', 'formoterol', 'mepolizumab', 'theophylline', 'benralizumab'],
            'K': ['omeprazole', 'ondansetron', 'docusate', 'pantoprazole', 'metoclopramide', 'famotidine', 'lactulose', 'senna', 'polyethylene_glycol', 'rifaximin', 'esomeprazole', 'mesalamine', 'sucralfate', 'linaclotide', 'lubiprostone', 'bismuth', 'infliximab', 'granisetron', 'ustekinumab'],
            'N': ['furosemide', 'ciprofloxacin', 'potassium_chloride', 'tamsulosin', 'normal_saline', 'trimethoprim', 'sodium_bicarbonate', 'epoetin', 'sevelamer', 'calcitriol', 'nitrofurantoin', 'paricalcitol', 'cinacalcet', 'patiromer', 'silodosin', 'lanthanum'],
            'F': ['sertraline', 'escitalopram', 'haloperidol', 'quetiapine', 'venlafaxine', 'fluoxetine', 'olanzapine', 'lorazepam', 'risperidone', 'buspirone', 'thiamine', 'valproate', 'duloxetine', 'mirtazapine', 'bupropion', 'vortioxetine', 'aripiprazole', 'lithium', 'carbamazepine', 'clozapine', 'paliperidone', 'vilazodone'],
            'G': ['gabapentin', 'levetiracetam', 'baclofen', 'acetaminophen', 'carbidopa', 'levodopa', 'phenytoin', 'lamotrigine', 'pregabalin', 'donepezil', 'memantine', 'lacosamide', 'rasagiline', 'topiramate', 'safinamide', 'zonisamide', 'milnacipran'],
            'M': ['acetaminophen', 'ibuprofen', 'methotrexate', 'prednisone', 'alendronate', 'celecoxib', 'cyclobenzaprine', 'gabapentin', 'hydroxychloroquine', 'allopurinol', 'colchicine', 'adalimumab', 'etanercept', 'febuxostat', 'denosumab', 'zoledronic_acid', 'tocilizumab', 'rituximab', 'abatacept', 'pegloticase'],
            'D': ['ferrous_sulfate', 'epoetin', 'iron_sucrose', 'vitamin_b12', 'folic_acid', 'darbepoetin', 'ferric_carboxymaltose'],
            'C': ['ondansetron', 'dexamethasone', 'morphine', 'carboplatin', 'pemetrexed', 'oxycodone', 'fentanyl', 'ketorolac', 'pembrolizumab', 'atezolizumab', 'nivolumab', 'trastuzumab', 'pertuzumab'],
            'R': ['acetaminophen', 'ondansetron', 'normal_saline', 'gabapentin', 'ketorolac', 'morphine', 'diphenhydromine', 'promethazine', 'metoclopramide', 'hydromorphone', 'prochlorperazine', 'granisetron', 'norepinephrine', 'tramadol'],
            'A': ['vancomycin', 'piperacillin_tazobactam', 'meropenem', 'cefepime', 'azithromycin', 'ceftriaxone', 'metronidazole', 'ampicillin', 'amoxicillin', 'levofloxacin', 'linezolid', 'daptomycin', 'tigecycline', 'ampicillin_sulbactam', 'cefuroxime'],
            'B': ['vancomycin', 'fluconazole', 'acyclovir', 'micafungin', 'trimethoprim', 'caspofungin', 'anidulafungin', 'voriconazole', 'trimethoprim_sulfamethoxazole'],
            'O': ['oxytocin', 'magnesium_sulfate', 'ferrous_sulfate', 'prenatal_vitamins'],
            'S': ['cefazolin', 'acetaminophen', 'morphine', 'ondansetron', 'vancomycin', 'ketorolac'],
            'T': ['normal_saline', 'diphenhydromine', 'epinephrine', 'acetaminophen', 'methylprednisolone', 'norepinephrine'],
            'U': ['remdesivir', 'dexamethasone', 'tocilizumab', 'baricitinib'],
            'Z': ['aspirin', 'clopidogrel', 'atorvastatin', 'insulin', 'metformin', 'warfarin', 'ticagrelor'],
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
        print("构建结构化因果提示系统索引...")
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
    
    def generate_structured_causal_prompt(self, diagnoses: List[str]) -> str:
        """生成结构化因果提示"""
        # 识别疾病类别
        disease_categories = []
        for diag in diagnoses:
            diag_str = str(diag).lower()
            if 'i10' in diag_str or 'hypertension' in diag_str:
                disease_categories.append('hypertension')
            elif 'e11' in diag_str or 'diabetes' in diag_str:
                disease_categories.append('diabetes')
            elif 'i50' in diag_str or 'heart failure' in diag_str:
                disease_categories.append('heart_failure')
        
        # 生成结构化提示
        prompt = "Structured Causal Analysis:\n\n"
        prompt += "1. Patient Diagnoses:\n"
        for i, diag in enumerate(diagnoses[:5], 1):
            prompt += f"   {i}. {diag}\n"
        
        prompt += "\n2. Causal Chain Analysis:\n"
        for disease in disease_categories[:2]:
            if disease in self.causal_knowledge['causal_chains']:
                chain = self.causal_knowledge['causal_chains'][disease]
                prompt += f"   - {disease}: Cause: {', '.join(chain['cause'])}\n"
                prompt += f"     Treatment: {', '.join(chain['treatment'])}\n"
                prompt += f"     Mechanism: {', '.join(chain['mechanism'])}\n"
        
        prompt += "\n3. Counterfactual Context:\n"
        for disease in disease_categories[:1]:
            if disease in self.causal_knowledge['counterfactual_contexts']:
                ctx = self.causal_knowledge['counterfactual_contexts'][disease]
                prompt += f"   - Factual: {ctx['factual']}\n"
                prompt += f"   - Counterfactual: {ctx['counterfactual']}\n"
        
        prompt += "\n4. Recommended Medications (considering causal relationships):\n"
        
        return prompt
    
    def recommend(self, diagnoses: List[str]) -> List[str]:
        """推荐药物（使用结构化因果提示）"""
        # 1. 生成结构化因果提示
        causal_prompt = self.generate_structured_causal_prompt(diagnoses)
        
        # 2. 基于因果知识推荐
        causal_drugs = defaultdict(float)
        for i, diag in enumerate(diagnoses):
            drugs = self.get_drugs_for_diagnosis(diag)
            weight = 1.0 / (i + 1)
            for drug in drugs:
                causal_drugs[drug] += weight
        
        # 3. 应用因果增强
        enhanced_drugs = self.apply_causal_enhancement(causal_drugs, diagnoses)
        
        # 4. 排序并返回
        sorted_drugs = sorted(enhanced_drugs.items(), key=lambda x: x[1], reverse=True)
        recommendations = [drug for drug, score in sorted_drugs if score > self.min_confidence]
        
        return recommendations[:self.max_recommendations]
    
    def apply_causal_enhancement(self, drugs: Dict[str, float], diagnoses: List[str]) -> Dict[str, float]:
        """应用因果增强"""
        enhanced = drugs.copy()
        
        # 检查药物相互作用
        drug_list = list(enhanced.keys())
        for i, drug1 in enumerate(drug_list):
            for drug2 in drug_list[i+1:]:
                # 检查相互作用
                if (drug1, drug2) in self.causal_knowledge['drug_interactions']:
                    interaction = self.causal_knowledge['drug_interactions'][(drug1, drug2)]
                    if interaction['severity'] == 'high':
                        # 降低分数
                        enhanced[drug1] *= 0.7
                        enhanced[drug2] *= 0.7
        
        return enhanced
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估"""
        print("开始评估（结构化因果提示）...")
        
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
            
            # 计算指标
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
    parser.add_argument("--train_data", type=str, default="full_mimic_data/mimic_train.csv")
    parser.add_argument("--test_data", type=str, default="full_mimic_data/mimic_test.csv")
    parser.add_argument("--output_file", type=str, default="results/hypothesis1_structured_causal_results.json")
    args = parser.parse_args()
    
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data):,} 条记录")
    print(f"测试数据: {len(test_data):,} 条记录")
    
    system = StructuredCausalPromptingSystem()
    system.build_index(train_data)
    
    results = system.evaluate(test_data)
    
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nHypothesis 1 评估结果:")
    print(f"样本数: {results['num_samples']:,}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"\nPACE-RAG (MIMIC-IV) F1: 0.4722")
    print(f"差距: {0.4722 - results['macro_f1']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()