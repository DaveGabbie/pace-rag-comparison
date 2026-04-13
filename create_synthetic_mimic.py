#!/usr/bin/env python3
"""
创建模拟 MIMIC-IV 数据用于实验
生成与 PACE-RAG 兼容的数据格式
"""

import pandas as pd
import numpy as np
import random
import json
from pathlib import Path

def create_synthetic_mimic_data(num_patients=100, output_dir="data"):
    """
    创建模拟的 MIMIC-IV 数据
    
    Args:
        num_patients: 患者数量
        output_dir: 输出目录
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 设置随机种子
    np.random.seed(42)
    random.seed(42)
    
    # 1. 创建 admissions.csv
    admissions = []
    for i in range(num_patients):
        subject_id = i + 1000
        hadm_id = i + 10000
        admissions.append({
            'subject_id': subject_id,
            'hadm_id': hadm_id,
            'admittime': f'2020-01-{i%28+1:02d} 10:00:00',
            'dischtime': f'2020-01-{i%28+1:02d} 18:00:00',
            'deathtime': None,
            'admission_type': 'EMERGENCY' if i % 3 == 0 else 'ELECTIVE',
            'admission_location': 'EMERGENCY ROOM ADMIT',
            'discharge_location': 'HOME' if i % 2 == 0 else 'SNF',
            'insurance': 'Medicare' if i % 2 == 0 else 'Private',
            'language': 'ENGLISH',
            'marital_status': 'MARRIED' if i % 2 == 0 else 'SINGLE',
            'ethnicity': 'WHITE' if i % 3 == 0 else 'BLACK' if i % 3 == 1 else 'HISPANIC'
        })
    
    df_admissions = pd.DataFrame(admissions)
    df_admissions.to_csv(output_dir / 'admissions.csv', index=False)
    print(f"Created admissions.csv with {len(df_admissions)} records")
    
    # 2. 创建 d_icd_diagnoses.csv (诊断代码字典)
    icd_codes = [
        ('I10', 'Essential hypertension'),
        ('E11.9', 'Type 2 diabetes mellitus without complications'),
        ('I50.9', 'Heart failure, unspecified'),
        ('J44.9', 'Chronic obstructive pulmonary disease'),
        ('N18.9', 'Chronic kidney disease, unspecified'),
        ('F03', 'Unspecified dementia'),
        ('M54.5', 'Low back pain'),
        ('K21.0', 'Gastro-esophageal reflux disease with esophagitis'),
        ('E78.5', 'Hyperlipidemia, unspecified'),
        ('I25.10', 'Atherosclerotic heart disease'),
    ]
    
    d_icd_diagnoses = []
    for i, (code, desc) in enumerate(icd_codes):
        d_icd_diagnoses.append({
            'icd_code': code,
            'icd_version': '10',
            'long_title': desc
        })
    
    df_d_icd = pd.DataFrame(d_icd_diagnoses)
    df_d_icd.to_csv(output_dir / 'd_icd_diagnoses.csv', index=False)
    print(f"Created d_icd_diagnoses.csv with {len(df_d_icd)} records")
    
    # 3. 创建 diagnoses_icd.csv (患者诊断)
    diagnoses = []
    for i in range(num_patients):
        subject_id = i + 1000
        hadm_id = i + 10000
        # 每个患者有1-3个诊断
        num_diagnoses = random.randint(1, 3)
        selected_codes = random.sample(icd_codes, num_diagnoses)
        for j, (code, _) in enumerate(selected_codes):
            diagnoses.append({
                'subject_id': subject_id,
                'hadm_id': hadm_id,
                'seq_num': j + 1,
                'icd_code': code,
                'icd_version': '10'
            })
    
    df_diagnoses = pd.DataFrame(diagnoses)
    df_diagnoses.to_csv(output_dir / 'diagnoses_icd.csv', index=False)
    print(f"Created diagnoses_icd.csv with {len(df_diagnoses)} records")
    
    # 4. 创建 prescriptions.csv (处方)
    # 常见药物列表
    common_drugs = [
        'Lisinopril', 'Metformin', 'Amlodipine', 'Omeprazole', 'Levothyroxine',
        'Atorvastatin', 'Metoprolol', 'Losartan', 'Gabapentin', 'Hydrochlorothiazide',
        'Sertraline', 'Furosemide', 'Pantoprazole', 'Warfarin', 'Prednisone',
        'Tramadol', 'Escitalopram', 'Insulin', 'Clopidogrel', 'Albuterol'
    ]
    
    prescriptions = []
    for i in range(num_patients):
        subject_id = i + 1000
        hadm_id = i + 10000
        # 每个患者有2-5种药物
        num_drugs = random.randint(2, 5)
        selected_drugs = random.sample(common_drugs, num_drugs)
        for drug in selected_drugs:
            prescriptions.append({
                'subject_id': subject_id,
                'hadm_id': hadm_id,
                'drug': drug,
                'drug_name_generic': drug.upper(),
                'drug_type': 'MAIN' if random.random() > 0.3 else 'BASE',
                'formulary_drug_cd': drug[:3].upper(),
                'gsn': f'{random.randint(10000, 99999)}',
                'ndc': f'{random.randint(1000000000, 9999999999)}',
                'prod_strength': f'{random.choice([5, 10, 20, 25, 50, 100])} mg',
                'dose_val_rx': f'{random.choice([1, 2, 5, 10])}',
                'dose_unit_rx': 'mg',
                'form_val_disp': f'{random.choice([1, 2, 3, 4, 5])}',
                'form_unit_disp': 'TAB',
                'route': random.choice(['PO', 'IV', 'IM', 'SC'])
            })
    
    df_prescriptions = pd.DataFrame(prescriptions)
    df_prescriptions.to_csv(output_dir / 'prescriptions.csv', index=False)
    print(f"Created prescriptions.csv with {len(df_prescriptions)} records")
    
    # 5. 创建 demo_atc_mapping.csv (NDC到ATC映射)
    atc_mapping = []
    for drug in common_drugs:
        atc_mapping.append({
            'drug_name': drug.upper(),
            'atc_code': f'A{random.randint(10, 99)}{random.randint(10, 99)}{random.randint(10, 99)}',
            'atc_name': f'{drug} - Therapeutic group'
        })
    
    df_atc = pd.DataFrame(atc_mapping)
    df_atc.to_csv(output_dir / 'demo_atc_mapping.csv', index=False)
    print(f"Created demo_atc_mapping.csv with {len(df_atc)} records")
    
    # 6. 创建处理后的数据集 (mimic_train.csv 和 mimic_test.csv)
    # 按照 PACE-RAG 的格式创建
    
    # 创建诊断列表格式
    diagnoses_list = []
    for i in range(num_patients):
        subject_id = i + 1000
        hadm_id = i + 10000
        # 获取该患者的诊断
        patient_diagnoses = df_diagnoses[df_diagnoses['subject_id'] == subject_id]
        diag_list = []
        for _, row in patient_diagnoses.iterrows():
            # 获取诊断描述
            icd_code = row['icd_code']
            desc_row = df_d_icd[df_d_icd['icd_code'] == icd_code]
            if not desc_row.empty:
                diag_list.append(desc_row.iloc[0]['long_title'])
        
        # 获取处方
        patient_prescriptions = df_prescriptions[df_prescriptions['subject_id'] == subject_id]
        drug_list = patient_prescriptions['drug'].tolist()
        
        diagnoses_list.append({
            'subject_id': subject_id,
            'hadm_id': hadm_id,
            'diagnoses': str(diag_list),
            'prescriptions': str(drug_list),
            'admittime': f'2020-01-{i%28+1:02d} 10:00:00',
            'dischtime': f'2020-01-{i%28+1:02d} 18:00:00',
            'age': random.randint(18, 90),
            'gender': 'M' if random.random() > 0.5 else 'F'
        })
    
    df_all = pd.DataFrame(diagnoses_list)
    
    # 分割训练集和测试集 (80% 训练, 20% 测试)
    train_size = int(num_patients * 0.8)
    df_train = df_all[:train_size]
    df_test = df_all[train_size:]
    
    df_train.to_csv(output_dir / 'mimic_train.csv', index=False)
    df_test.to_csv(output_dir / 'mimic_test.csv', index=False)
    
    print(f"\nCreated mimic_train.csv with {len(df_train)} records")
    print(f"Created mimic_test.csv with {len(df_test)} records")
    
    # 保存数据摘要
    summary = {
        'num_patients': num_patients,
        'num_train': len(df_train),
        'num_test': len(df_test),
        'diagnosis_codes': [code for code, _ in icd_codes],
        'common_drugs': common_drugs,
        'data_format': {
            'diagnoses': 'List of diagnosis descriptions',
            'prescriptions': 'List of drug names',
            'columns': list(df_all.columns)
        }
    }
    
    with open(output_dir / 'data_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nData summary saved to {output_dir / 'data_summary.json'}")
    return summary

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create synthetic MIMIC-IV data")
    parser.add_argument("--num_patients", type=int, default=100, help="Number of patients")
    parser.add_argument("--output_dir", type=str, default="data", help="Output directory")
    args = parser.parse_args()
    
    create_synthetic_mimic_data(args.num_patients, args.output_dir)