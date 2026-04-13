#!/usr/bin/env python3
"""
处理真实 MIMIC-IV 数据
准备训练集和测试集
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from collections import defaultdict

class MIMICDataProcessor:
    """MIMIC-IV 数据处理器"""
    
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.diagnoses = None
        self.prescriptions = None
        self.drug_interactions = None
        self.drug_info = None
        
    def load_data(self):
        """加载 MIMIC-IV 数据"""
        print("加载 MIMIC-IV 数据...")
        
        # 加载诊断数据
        diag_file = self.data_path / "diagnoses_icd-2.csv"
        if diag_file.exists():
            self.diagnoses = pd.read_csv(diag_file)
            print(f"诊断数据: {len(self.diagnoses)} 条记录")
        else:
            print(f"警告: 诊断文件不存在: {diag_file}")
        
        # 加载处方数据
        rx_file = self.data_path / "prescriptions-2.csv"
        if rx_file.exists():
            self.prescriptions = pd.read_csv(rx_file)
            print(f"处方数据: {len(self.prescriptions)} 条记录")
        else:
            print(f"警告: 处方文件不存在: {rx_file}")
        
        # 加载药物相互作用数据
        ddi_file = self.data_path / "drug-DDI.csv"
        if ddi_file.exists():
            self.drug_interactions = pd.read_csv(ddi_file)
            print(f"药物相互作用数据: {len(self.drug_interactions)} 条记录")
        
        # 加载药物信息
        drug_info_file = self.data_path / "drugbank_drugs_info.csv"
        if drug_info_file.exists():
            self.drug_info = pd.read_csv(drug_info_file)
            print(f"药物信息数据: {len(self.drug_info)} 条记录")
    
    def get_patient_admissions(self):
        """获取患者住院记录"""
        if self.diagnoses is None:
            return None
        
        # 获取唯一的患者-住院记录
        admissions = self.diagnoses[['subject_id', 'hadm_id']].drop_duplicates()
        print(f"总住院记录数: {len(admissions)}")
        
        # 获取每个住院的诊断列表
        admission_diagnoses = {}
        for _, row in self.diagnoses.iterrows():
            key = (row['subject_id'], row['hadm_id'])
            if key not in admission_diagnoses:
                admission_diagnoses[key] = []
            admission_diagnoses[key].append(row['icd_code'])
        
        return admissions, admission_diagnoses
    
    def get_prescriptions_for_admission(self):
        """获取每个住院的处方"""
        if self.prescriptions is None:
            return {}
        
        # 按住院记录分组处方
        admission_prescriptions = {}
        for _, row in self.prescriptions.iterrows():
            key = (row['subject_id'], row['hadm_id'])
            if key not in admission_prescriptions:
                admission_prescriptions[key] = []
            
            drug_name = row['drug']
            if pd.notna(drug_name):
                admission_prescriptions[key].append(drug_name)
        
        return admission_prescriptions
    
    def create_dataset(self, min_admissions_per_patient=2, max_patients=1000):
        """创建数据集"""
        print("创建数据集...")
        
        # 获取住院记录和诊断
        admissions, admission_diagnoses = self.get_patient_admissions()
        admission_prescriptions = self.get_prescriptions_for_admission()
        
        # 按患者分组
        patient_admissions = defaultdict(list)
        for _, row in admissions.iterrows():
            patient_admissions[row['subject_id']].append(row['hadm_id'])
        
        # 筛选有足够住院记录的患者
        eligible_patients = []
        for patient_id, hadm_list in patient_admissions.items():
            if len(hadm_list) >= min_admissions_per_patient:
                eligible_patients.append(patient_id)
        
        print(f"符合条件的患者数: {len(eligible_patients)}")
        
        # 限制患者数量
        if len(eligible_patients) > max_patients:
            np.random.seed(42)
            eligible_patients = np.random.choice(eligible_patients, max_patients, replace=False)
            print(f"随机选择 {max_patients} 名患者")
        
        # 创建数据集
        dataset = []
        for patient_id in eligible_patients:
            hadm_list = patient_admissions[patient_id]
            
            # 按时间排序（这里简化处理，假设hadm_id越大时间越晚）
            hadm_list = sorted(hadm_list)
            
            for hadm_id in hadm_list:
                key = (patient_id, hadm_id)
                
                # 获取诊断
                diagnoses = admission_diagnoses.get(key, [])
                
                # 获取处方
                prescriptions = admission_prescriptions.get(key, [])
                
                if diagnoses and prescriptions:
                    dataset.append({
                        'subject_id': patient_id,
                        'hadm_id': hadm_id,
                        'diagnoses': diagnoses,
                        'prescriptions': prescriptions,
                        'num_diagnoses': len(diagnoses),
                        'num_prescriptions': len(prescriptions)
                    })
        
        print(f"总数据集大小: {len(dataset)} 条记录")
        return dataset
    
    def split_train_test(self, dataset, test_ratio=0.2, seed=42):
        """分割训练集和测试集"""
        np.random.seed(seed)
        np.random.shuffle(dataset)
        
        split_idx = int(len(dataset) * (1 - test_ratio))
        train_data = dataset[:split_idx]
        test_data = dataset[split_idx:]
        
        print(f"训练集: {len(train_data)} 条记录")
        print(f"测试集: {len(test_data)} 条记录")
        
        return train_data, test_data
    
    def save_dataset(self, train_data, test_data, output_dir="real_data"):
        """保存数据集"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # 转换为DataFrame并保存
        train_df = pd.DataFrame(train_data)
        test_df = pd.DataFrame(test_data)
        
        # 将列表转换为字符串以便保存CSV
        train_df['diagnoses'] = train_df['diagnoses'].apply(lambda x: str(x))
        train_df['prescriptions'] = train_df['prescriptions'].apply(lambda x: str(x))
        
        test_df['diagnoses'] = test_df['diagnoses'].apply(lambda x: str(x))
        test_df['prescriptions'] = test_df['prescriptions'].apply(lambda x: str(x))
        
        # 保存CSV
        train_df.to_csv(output_dir / "mimic_train.csv", index=False)
        test_df.to_csv(output_dir / "mimic_test.csv", index=False)
        
        # 保存JSON格式（更完整）
        with open(output_dir / "train_data.json", 'w') as f:
            json.dump(train_data, f, indent=2, ensure_ascii=False)
        
        with open(output_dir / "test_data.json", 'w') as f:
            json.dump(test_data, f, indent=2, ensure_ascii=False)
        
        # 保存数据摘要
        summary = {
            'total_patients': len(set([d['subject_id'] for d in dataset])),
            'total_admissions': len(dataset),
            'train_size': len(train_data),
            'test_size': len(test_data),
            'avg_diagnoses_per_admission': np.mean([d['num_diagnoses'] for d in dataset]),
            'avg_prescriptions_per_admission': np.mean([d['num_prescriptions'] for d in dataset]),
            'unique_drugs': len(set([drug for d in dataset for drug in d['prescriptions']])),
            'unique_diagnoses': len(set([diag for d in dataset for diag in d['diagnoses']]))
        }
        
        with open(output_dir / "data_summary.json", 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"数据集已保存到: {output_dir}")
        print(f"数据摘要: {summary}")
        
        return summary

def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description="Process real MIMIC-IV data")
    parser.add_argument("--data_path", type=str, 
                       default="/Users/zhaodi/Documents/Data/MIMIC",
                       help="MIMIC-IV 数据路径")
    parser.add_argument("--output_dir", type=str, default="real_data",
                       help="输出目录")
    parser.add_argument("--max_patients", type=int, default=500,
                       help="最大患者数")
    parser.add_argument("--test_ratio", type=float, default=0.2,
                       help="测试集比例")
    args = parser.parse_args()
    
    # 创建处理器
    processor = MIMICDataProcessor(args.data_path)
    
    # 加载数据
    processor.load_data()
    
    # 创建数据集
    dataset = processor.create_dataset(max_patients=args.max_patients)
    
    if not dataset:
        print("错误: 无法创建数据集")
        return
    
    # 分割训练集和测试集
    train_data, test_data = processor.split_train_test(
        dataset, test_ratio=args.test_ratio)
    
    # 保存数据集
    summary = processor.save_dataset(train_data, test_data, args.output_dir)
    
    print("\n数据处理完成！")

if __name__ == "__main__":
    main()