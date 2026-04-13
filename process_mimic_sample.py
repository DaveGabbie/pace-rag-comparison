#!/usr/bin/env python3
"""
处理 MIMIC-IV 数据样本（更小规模）
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

def process_mimic_sample(data_path, output_dir="real_data_sample", max_patients=100):
    """处理 MIMIC 数据样本"""
    print("开始处理 MIMIC-IV 数据样本...")
    
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 1. 先查看数据大小
    print("检查数据文件大小...")
    diag_file = data_path / "diagnoses_icd-2.csv"
    rx_file = data_path / "prescriptions-2.csv"
    
    if not diag_file.exists() or not rx_file.exists():
        print("错误: 数据文件不存在")
        return
    
    # 2. 只读取前10000行来了解数据结构
    print("读取数据样本...")
    
    # 读取诊断数据样本
    diag_sample = pd.read_csv(diag_file, nrows=10000)
    print(f"诊断数据样本: {len(diag_sample)} 行")
    print(f"诊断数据列: {list(diag_sample.columns)}")
    
    # 读取处方数据样本
    rx_sample = pd.read_csv(rx_file, nrows=10000, dtype={'drug': str})
    print(f"处方数据样本: {len(rx_sample)} 行")
    print(f"处方数据列: {list(rx_sample.columns)}")
    
    # 3. 获取样本中的患者ID
    print("获取样本患者...")
    sample_patients = set(diag_sample['subject_id'].unique())
    print(f"样本中患者数: {len(sample_patients)}")
    
    # 4. 限制患者数量
    if len(sample_patients) > max_patients:
        np.random.seed(42)
        sample_patients = np.random.choice(list(sample_patients), max_patients, replace=False)
        print(f"随机选择 {max_patients} 名患者")
    
    # 5. 从完整数据中提取这些患者的数据
    print("提取选定患者的数据...")
    
    # 提取诊断数据
    print("提取诊断数据...")
    selected_diagnoses = []
    chunk_size = 50000
    
    for chunk in pd.read_csv(diag_file, chunksize=chunk_size):
        # 筛选选定的患者
        chunk_selected = chunk[chunk['subject_id'].isin(sample_patients)]
        if not chunk_selected.empty:
            selected_diagnoses.append(chunk_selected)
        
        # 如果已经收集了足够的数据，就停止
        if len(selected_diagnoses) > 0 and sum(len(df) for df in selected_diagnoses) > 100000:
            break
    
    if selected_diagnoses:
        diagnoses = pd.concat(selected_diagnoses, ignore_index=True)
        print(f"提取的诊断数据: {len(diagnoses)} 条记录")
    else:
        print("未找到诊断数据")
        return
    
    # 提取处方数据
    print("提取处方数据...")
    selected_prescriptions = []
    
    for chunk in pd.read_csv(rx_file, chunksize=chunk_size, dtype={'drug': str}):
        # 筛选选定的患者
        chunk_selected = chunk[chunk['subject_id'].isin(sample_patients)]
        if not chunk_selected.empty:
            selected_prescriptions.append(chunk_selected)
        
        # 如果已经收集了足够的数据，就停止
        if len(selected_prescriptions) > 0 and sum(len(df) for df in selected_prescriptions) > 100000:
            break
    
    if selected_prescriptions:
        prescriptions = pd.concat(selected_prescriptions, ignore_index=True)
        print(f"提取的处方数据: {len(prescriptions)} 条记录")
    else:
        print("未找到处方数据")
        return
    
    # 6. 创建数据集
    print("创建数据集...")
    
    # 创建诊断字典
    diagnosis_dict = {}
    for _, row in diagnoses.iterrows():
        key = (row['subject_id'], row['hadm_id'])
        if key not in diagnosis_dict:
            diagnosis_dict[key] = []
        diagnosis_dict[key].append(row['icd_code'])
    
    # 创建处方字典
    prescription_dict = {}
    for _, row in prescriptions.iterrows():
        key = (row['subject_id'], row['hadm_id'])
        if key not in prescription_dict:
            prescription_dict[key] = []
        drug = row['drug']
        if pd.notna(drug):
            prescription_dict[key].append(drug)
    
    # 获取唯一的患者-住院记录
    admissions = diagnoses[['subject_id', 'hadm_id']].drop_duplicates()
    print(f"总住院记录数: {len(admissions)}")
    
    # 按患者分组
    patient_admissions = defaultdict(list)
    for _, row in admissions.iterrows():
        patient_admissions[row['subject_id']].append(row['hadm_id'])
    
    # 7. 构建数据集
    dataset = []
    for patient_id in sample_patients:
        hadm_list = patient_admissions.get(patient_id, [])
        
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
    
    print(f"总数据集大小: {len(dataset)} 条记录")
    
    if not dataset:
        print("错误: 无法创建数据集")
        return
    
    # 8. 分割训练集和测试集
    print("分割训练集和测试集...")
    np.random.seed(42)
    np.random.shuffle(dataset)
    
    test_ratio = 0.2
    split_idx = int(len(dataset) * (1 - test_ratio))
    train_data = dataset[:split_idx]
    test_data = dataset[split_idx:]
    
    print(f"训练集: {len(train_data)} 条记录")
    print(f"测试集: {len(test_data)} 条记录")
    
    # 9. 保存数据集
    print("保存数据集...")
    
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
    
    # 10. 计算统计信息
    print("计算统计信息...")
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
    
    print(f"\n数据处理完成！")
    print(f"数据已保存到: {output_dir}")
    print(f"数据摘要:")
    print(f"  总患者数: {summary['total_patients']}")
    print(f"  总住院记录: {summary['total_admissions']}")
    print(f"  训练集大小: {summary['train_size']}")
    print(f"  测试集大小: {summary['test_size']}")
    print(f"  平均诊断数: {summary['avg_diagnoses_per_admission']:.2f}")
    print(f"  平均处方数: {summary['avg_prescriptions_per_admission']:.2f}")
    print(f"  唯一药物数: {summary['unique_drugs']}")
    print(f"  唯一诊断数: {summary['unique_diagnoses']}")
    
    return summary

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Process MIMIC-IV data sample")
    parser.add_argument("--data_path", type=str, 
                       default="/Users/zhaodi/Documents/Data/MIMIC",
                       help="MIMIC-IV 数据路径")
    parser.add_argument("--output_dir", type=str, default="real_data_sample",
                       help="输出目录")
    parser.add_argument("--max_patients", type=int, default=100,
                       help="最大患者数")
    args = parser.parse_args()
    
    process_mimic_sample(args.data_path, args.output_dir, args.max_patients)