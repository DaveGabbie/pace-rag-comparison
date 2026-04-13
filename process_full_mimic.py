#!/usr/bin/env python3
"""
处理完整MIMIC-IV数据
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

def process_full_mimic(data_path, output_dir="full_mimic_data", max_patients=5000):
    """处理完整MIMIC数据"""
    print("=" * 80)
    print("处理完整MIMIC-IV数据")
    print("=" * 80)
    
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 1. 加载诊断数据
    print("\n1. 加载诊断数据...")
    diag_file = data_path / "diagnoses_icd-2.csv"
    if not diag_file.exists():
        print(f"错误: 诊断文件不存在: {diag_file}")
        return None
    
    # 分块读取诊断数据
    print("   分块读取诊断数据...")
    diag_chunks = []
    chunk_size = 100000
    total_rows = 0
    
    for chunk in pd.read_csv(diag_file, chunksize=chunk_size, 
                            usecols=['subject_id', 'hadm_id', 'icd_code']):
        diag_chunks.append(chunk)
        total_rows += len(chunk)
        print(f"   已读取 {total_rows:,} 行诊断数据...")
    
    diagnoses = pd.concat(diag_chunks, ignore_index=True)
    print(f"   总诊断数据: {len(diagnoses):,} 条记录")
    
    # 2. 加载处方数据
    print("\n2. 加载处方数据...")
    rx_file = data_path / "prescriptions-2.csv"
    if not rx_file.exists():
        print(f"错误: 处方文件不存在: {rx_file}")
        return None
    
    # 分块读取处方数据
    print("   分块读取处方数据...")
    rx_chunks = []
    total_rows = 0
    
    for chunk in pd.read_csv(rx_file, chunksize=chunk_size, 
                            usecols=['subject_id', 'hadm_id', 'drug'],
                            dtype={'drug': str}):
        # 过滤掉空值
        chunk = chunk.dropna(subset=['drug'])
        rx_chunks.append(chunk)
        total_rows += len(chunk)
        print(f"   已读取 {total_rows:,} 行处方数据...")
    
    prescriptions = pd.concat(rx_chunks, ignore_index=True)
    print(f"   总处方数据: {len(prescriptions):,} 条记录")
    
    # 3. 获取唯一的患者-住院记录
    print("\n3. 处理住院记录...")
    admissions = diagnoses[['subject_id', 'hadm_id']].drop_duplicates()
    print(f"   总住院记录数: {len(admissions):,}")
    
    # 4. 按患者分组
    print("\n4. 按患者分组...")
    patient_admissions = defaultdict(list)
    for _, row in admissions.iterrows():
        patient_admissions[row['subject_id']].append(row['hadm_id'])
    
    print(f"   总患者数: {len(patient_admissions):,}")
    
    # 5. 筛选有足够住院记录的患者（至少2次）
    min_admissions = 2
    eligible_patients = []
    for patient_id, hadm_list in patient_admissions.items():
        if len(hadm_list) >= min_admissions:
            eligible_patients.append(patient_id)
    
    print(f"   符合条件的患者数（至少{min_admissions}次住院）: {len(eligible_patients):,}")
    
    # 6. 限制患者数量（如果需要）
    if len(eligible_patients) > max_patients:
        print(f"\n5. 随机选择 {max_patients:,} 名患者...")
        np.random.seed(42)
        eligible_patients = np.random.choice(eligible_patients, max_patients, replace=False)
    else:
        print(f"\n5. 使用所有 {len(eligible_patients):,} 名符合条件的患者")
        max_patients = len(eligible_patients)
    
    # 7. 创建诊断字典
    print("\n6. 创建诊断字典...")
    diagnosis_dict = {}
    for _, row in diagnoses.iterrows():
        key = (row['subject_id'], row['hadm_id'])
        if key not in diagnosis_dict:
            diagnosis_dict[key] = []
        diagnosis_dict[key].append(row['icd_code'])
    
    # 8. 创建处方字典
    print("   创建处方字典...")
    prescription_dict = {}
    for _, row in prescriptions.iterrows():
        key = (row['subject_id'], row['hadm_id'])
        if key not in prescription_dict:
            prescription_dict[key] = []
        prescription_dict[key].append(row['drug'])
    
    # 9. 构建数据集
    print("\n7. 构建数据集...")
    dataset = []
    
    for i, patient_id in enumerate(eligible_patients):
        if (i + 1) % 100 == 0:
            print(f"   处理进度: {i+1}/{max_patients} 患者...")
        
        hadm_list = patient_admissions[patient_id]
        
        # 按时间排序（简化：按hadm_id排序）
        hadm_list = sorted(hadm_list)
        
        for hadm_id in hadm_list:
            key = (patient_id, hadm_id)
            
            # 获取诊断
            diagnoses_list = diagnosis_dict.get(key, [])
            
            # 获取处方
            prescriptions_list = prescription_dict.get(key, [])
            
            if diagnoses_list and prescriptions_list:
                dataset.append({
                    'subject_id': int(patient_id),
                    'hadm_id': int(hadm_id),
                    'diagnoses': diagnoses_list,
                    'prescriptions': prescriptions_list,
                    'num_diagnoses': len(diagnoses_list),
                    'num_prescriptions': len(prescriptions_list)
                })
    
    print(f"   总数据集大小: {len(dataset):,} 条记录")
    
    if not dataset:
        print("错误: 无法创建数据集")
        return None
    
    # 10. 分割训练集和测试集
    print("\n8. 分割训练集和测试集...")
    np.random.seed(42)
    np.random.shuffle(dataset)
    
    test_ratio = 0.2
    split_idx = int(len(dataset) * (1 - test_ratio))
    train_data = dataset[:split_idx]
    test_data = dataset[split_idx:]
    
    print(f"   训练集: {len(train_data):,} 条记录")
    print(f"   测试集: {len(test_data):,} 条记录")
    
    # 11. 保存数据集
    print("\n9. 保存数据集...")
    
    # 转换为DataFrame
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)
    
    # 将列表转换为字符串
    train_df['diagnoses'] = train_df['diagnoses'].apply(lambda x: str(x))
    train_df['prescriptions'] = train_df['prescriptions'].apply(lambda x: str(x))
    
    test_df['diagnoses'] = test_df['diagnoses'].apply(lambda x: str(x))
    test_df['prescriptions'] = test_df['prescriptions'].apply(lambda x: str(x))
    
    # 保存CSV
    train_df.to_csv(output_dir / "mimic_train.csv", index=False)
    test_df.to_csv(output_dir / "mimic_test.csv", index=False)
    
    # 保存JSON格式
    with open(output_dir / "train_data.json", 'w') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    
    with open(output_dir / "test_data.json", 'w') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)
    
    # 12. 计算统计信息
    print("\n10. 计算统计信息...")
    all_drugs = [drug for d in dataset for drug in d['prescriptions']]
    all_diagnoses = [diag for d in dataset for diag in d['diagnoses']]
    
    summary = {
        'total_patients': len(set([d['subject_id'] for d in dataset])),
        'total_admissions': len(dataset),
        'train_size': len(train_data),
        'test_size': len(test_data),
        'avg_diagnoses_per_admission': np.mean([d['num_diagnoses'] for d in dataset]),
        'avg_prescriptions_per_admission': np.mean([d['num_prescriptions'] for d in dataset]),
        'unique_drugs': len(set(all_drugs)),
        'unique_diagnoses': len(set(all_diagnoses)),
        'top_20_drugs': pd.Series(all_drugs).value_counts().head(20).to_dict(),
        'top_20_diagnoses': pd.Series(all_diagnoses).value_counts().head(20).to_dict()
    }
    
    with open(output_dir / "data_summary.json", 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n" + "=" * 80)
    print("数据处理完成！")
    print("=" * 80)
    print(f"\n数据已保存到: {output_dir}")
    print(f"\n数据摘要:")
    print(f"  总患者数: {summary['total_patients']:,}")
    print(f"  总住院记录: {summary['total_admissions']:,}")
    print(f"  训练集大小: {summary['train_size']:,}")
    print(f"  测试集大小: {summary['test_size']:,}")
    print(f"  平均诊断数: {summary['avg_diagnoses_per_admission']:.2f}")
    print(f"  平均处方数: {summary['avg_prescriptions_per_admission']:.2f}")
    print(f"  唯一药物数: {summary['unique_drugs']:,}")
    print(f"  唯一诊断数: {summary['unique_diagnoses']:,}")
    
    return summary

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Process full MIMIC-IV data")
    parser.add_argument("--data_path", type=str, 
                       default="/Users/zhaodi/Documents/Data/MIMIC",
                       help="MIMIC-IV 数据路径")
    parser.add_argument("--output_dir", type=str, default="full_mimic_data",
                       help="输出目录")
    parser.add_argument("--max_patients", type=int, default=5000,
                       help="最大患者数")
    args = parser.parse_args()
    
    process_full_mimic(args.data_path, args.output_dir, args.max_patients)