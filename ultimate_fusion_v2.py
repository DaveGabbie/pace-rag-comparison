#!/usr/bin/env python3
"""
终极融合系统 v2 - 目标超过PACE-RAG
融合：因果推理 + 语义RAG + 频率统计 + 多轮迭代 + 自适应权重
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
class UltimateFusionConfig:
    """终极融合配置"""
    # 检索配置 - 更激进
    retrieval_top_k: int = 20  # 增加检索数量
    similarity_threshold: float = 0.15  # 降低阈值提高召回
    
    # 生成配置
    max_recommendations: int = 20  # 增加推荐数量
    min_frequency_threshold: int = 2  # 最小出现次数
    
    # 多轮配置
    num_rounds: int = 4
    
    random_seed: int = 42

class ComprehensiveCausalGraph:
    """全面的因果推理图"""
    
    def __init__(self):
        # 扩展的疾病-药物映射（基于临床指南）
        self.disease_drug_map = {
            # 心血管
            'I10': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide', 'metoprolol'],
            'I2510': ['aspirin', 'atorvastatin', 'metoprolol', 'clopidogrel', 'lisinopril', 'nitroglycerin'],
            'I509': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone', 'digoxin', 'metoprolol'],
            'I5032': ['furosemide', 'lisinopril', 'carvedilol', 'spironolactone'],
            'I4891': ['warfarin', 'apixaban', 'metoprolol', 'diltiazem', 'amiodarone'],
            'I480': ['warfarin', 'metoprolol', 'diltiazem'],
            'I110': ['lisinopril', 'furosemide', 'carvedilol'],
            'I130': ['lisinopril', 'furosemide', 'spironolactone'],
            
            # 内分泌
            'E119': ['metformin', 'glipizide', 'sitagliptin', 'insulin', 'empagliflozin'],
            'E1165': ['insulin', 'metformin'],
            'E785': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin'],
            'E7800': ['atorvastatin'],
            'E039': ['levothyroxine'],
            'E871': ['sodium_chloride', 'potassium_chloride'],
            'E872': ['sodium_bicarbonate'],
            'E1142': ['metformin', 'gabapentin', 'insulin'],
            
            # 呼吸系统
            'J449': ['albuterol', 'tiotropium', 'fluticasone', 'prednisone', 'salmeterol'],
            'J45909': ['albuterol', 'fluticasone', 'montelukast', 'salmeterol'],
            
            # 消化系统
            'K219': ['omeprazole', 'pantoprazole', 'famotidine', 'esomeprazole'],
            'K210': ['omeprazole', 'pantoprazole'],
            'K7030': ['lactulose', 'rifaximin'],
            'K5669': ['polyethylene_glycol', 'docusate'],
            
            # 精神疾病
            'F329': ['sertraline', 'escitalopram', 'fluoxetine', 'venlafaxine', 'bupropion'],
            'F419': ['sertraline', 'buspirone', 'escitalopram'],
            'F1020': ['thiamine', 'folic_acid', 'multivitamin'],
            'F259': ['quetiapine', 'risperidone', 'olanzapine'],
            
            # 肾脏疾病
            'N179': ['furosemide', 'sodium_bicarbonate', 'calcium_carbonate', 'sevelamer'],
            'N189': ['epoetin', 'calcitriol', 'sevelamer'],
            'N183': ['epoetin', 'calcitriol'],
            
            # 感染
            'A419': ['vancomycin', 'piperacillin_tazobactam', 'meropenem'],
            
            # 疼痛
            'M545': ['acetaminophen', 'ibuprofen', 'gabapentin', 'tramadol', 'cyclobenzaprine'],
            'M549': ['acetaminophen', 'gabapentin'],
            
            # 贫血
            'D649': ['iron', 'epoetin', 'folic_acid', 'cyanocobalamin'],
            'D630': ['epoetin', 'iron'],
            
            # 神经系统
            'G4733': ['melatonin', 'trazodone', 'zolpidem'],
            'G936': ['mannitol', 'dexamethasone'],
            
            # 肿瘤
            'C9110': ['ondansetron', 'allopurinol', 'rasburicase'],
            
            # 其他
            'R509': ['acetaminophen', 'ibuprofen'],
            'R51': ['acetaminophen', 'gabapentin'],
            'Z7901': ['metformin', 'insulin'],  # 长期用药
            'Z794': ['aspirin', 'atorvastatin'],
            'Z955': ['aspirin', 'clopidogrel'],
        }
        
        # ICD前缀映射（用于未精确匹配的代码）
        self.icd_prefix_map = {
            'I': ['aspirin', 'lisinopril', 'atorvastatin', 'metoprolol', 'furosemide'],
            'E': ['metformin', 'insulin', 'levothyroxine'],
            'J': ['albuterol', 'prednisone', 'azithromycin'],
            'K': ['omeprazole', 'ondansetron', 'docusate'],
            'N': ['furosemide', 'potassium_chloride'],
            'F': ['sertraline', 'trazodone', 'quetiapine'],
            'G': ['gabapentin', 'levetiracetam', 'baclofen'],
            'M': ['acetaminophen', 'ibuprofen', 'gabapentin', 'cyclobenzaprine'],
            'D': ['iron', 'epoetin', 'folic_acid'],
            'C': ['ondansetron', 'dexamethasone'],
            'R': ['acetaminophen', 'ondansetron'],
            'Z': [],  # 长期用药代码，通常不需要额外药物
        }
        
        # 常见药物组合
        self.common_combinations = [
            ['lisinopril', 'hydrochlorothiazide'],  # 高血压
            ['aspirin', 'atorvastatin', 'metoprolol'],  # 冠心病
            ['metformin', 'glipizide'],  # 糖尿病
            ['albuterol', 'fluticasone'],  # 哮喘/COPD
            ['furosemide', 'spironolactone', 'lisinopril'],  # 心衰
            ['omeprazole', 'ondansetron'],  # 胃肠道
            ['acetaminophen', 'gabapentin'],  # 疼痛
            ['warfarin', 'aspirin'],  # 抗凝（需要谨慎）
        ]
    
    def get_causal_drugs(self, icd_codes: List[str]) -> Dict[str, float]:
        """获取因果推理推荐的药物"""
        drug_scores = defaultdict(float)
        
        for code in icd_codes:
            code_str = str(code).strip()
            
            # 精确匹配
            if code_str in self.disease_drug_map:
                for drug in self.disease_drug_map[code_str]:
                    drug_scores[drug] += 1.0
            else:
                # 前缀匹配
                if code_str and code_str[0] in self.icd_prefix_map:
                    for drug in self.icd_prefix_map[code_str[0]]:
                        drug_scores[drug] += 0.5
                
                # 更细粒度的前缀匹配（前3个字符）
                for disease_code, drugs in self.disease_drug_map.items():
                    if code_str.startswith(disease_code[:3]):
                        for drug in drugs:
                            drug_scores[drug] += 0.7
                        break
        
        # 添加常见组合
        matched_drugs = set(drug_scores.keys())
        for combo in self.common_combinations:
            if any(drug in matched_drugs for drug in combo):
                for drug in combo:
                    if drug not in drug_scores:
                        drug_scores[drug] += 0.3
        
        return dict(drug_scores)

class OfflineSemanticEmbedding:
    """离线语义嵌入"""
    
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.embedding_cache = {}
        
        # 疾病类别嵌入
        self.category_embeddings = self._create_category_embeddings()
    
    def _create_category_embeddings(self) -> Dict[str, np.ndarray]:
        """创建疾病类别嵌入"""
        categories = {
            'cardiovascular': ['I'],
            'endocrine': ['E'],
            'respiratory': ['J'],
            'gastrointestinal': ['K'],
            'genitourinary': ['N'],
            'neoplasm': ['C'],
            'mental': ['F'],
            'neurological': ['G'],
            'musculoskeletal': ['M'],
            'hematological': ['D'],
            'infectious': ['B', 'A'],
            'symptoms': ['R'],
            'external': ['V', 'W', 'X', 'Y'],
        }
        
        embeddings = {}
        for category, prefixes in categories.items():
            np.random.seed(hash(category) % (2**32))
            emb = np.random.randn(self.embedding_dim)
            embeddings[category] = emb / np.linalg.norm(emb)
        
        return embeddings
    
    def encode(self, text: str) -> np.ndarray:
        """编码文本"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        # 提取ICD代码
        icd_codes = re.findall(r'[A-Z]?\d+\.?\d*', text)
        
        if not icd_codes:
            np.random.seed(hash(text) % (2**32))
            embedding = np.random.randn(self.embedding_dim)
        else:
            # 基于ICD代码类别创建嵌入
            category_vecs = []
            for code in icd_codes:
                if code and code[0] in 'I':
                    category_vecs.append(self.category_embeddings['cardiovascular'])
                elif code and code[0] in 'E':
                    category_vecs.append(self.category_embeddings['endocrine'])
                elif code and code[0] in 'J':
                    category_vecs.append(self.category_embeddings['respiratory'])
                elif code and code[0] in 'K':
                    category_vecs.append(self.category_embeddings['gastrointestinal'])
                elif code and code[0] in 'F':
                    category_vecs.append(self.category_embeddings['mental'])
                elif code and code[0] in 'N':
                    category_vecs.append(self.category_embeddings['genitourinary'])
                else:
                    np.random.seed(hash(code) % (2**32))
                    category_vecs.append(np.random.randn(self.embedding_dim))
            
            if category_vecs:
                embedding = np.mean(category_vecs, axis=0)
            else:
                np.random.seed(hash(text) % (2**32))
                embedding = np.random.randn(self.embedding_dim)
        
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        self.embedding_cache[text] = embedding
        return embedding
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """批量编码"""
        return np.array([self.encode(text) for text in texts])

class UltimateFusionSystem:
    """终极融合系统"""
    
    def __init__(self, config: UltimateFusionConfig):
        self.config = config
        self.embedding_model = OfflineSemanticEmbedding()
        self.causal_graph = ComprehensiveCausalGraph()
        
        self.train_data = None
        self.train_embeddings = None
        self.drug_frequency = {}
        self.patient_drug_map = {}
    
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
        print("构建终极融合系统索引...")
        self.train_data = train_data
        
        # 准备诊断文本
        diagnosis_texts = []
        for idx, row in train_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            text = " ".join([str(d) for d in diagnoses])
            diagnosis_texts.append(text)
            
            # 保存患者-药物映射
            drugs = self.parse_list_cell(row['prescriptions'])
            patient_id = f"{row['subject_id']}_{row['hadm_id']}"
            self.patient_drug_map[patient_id] = drugs
        
        # 编码
        print("编码诊断文本...")
        self.train_embeddings = self.embedding_model.encode_batch(diagnosis_texts)
        
        # 统计药物频率
        self.drug_frequency = {}
        for _, row in train_data.iterrows():
            drugs = self.parse_list_cell(row['prescriptions'])
            for drug in drugs:
                drug_norm = self.normalize_drug_name(drug)
                self.drug_frequency[drug_norm] = self.drug_frequency.get(drug_norm, 0) + 1
        
        print(f"索引构建完成: {len(train_data)} 条训练记录")
    
    def retrieve_similar_patients(self, query_diagnoses: List[str], top_k: int = None) -> List[Dict]:
        """检索相似患者"""
        if top_k is None:
            top_k = self.config.retrieval_top_k
        
        # 编码查询
        query_text = " ".join([str(d) for d in query_diagnoses])
        query_embedding = self.embedding_model.encode(query_text)
        
        # 计算相似度
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        train_norms = self.train_embeddings / (np.linalg.norm(self.train_embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = np.dot(train_norms, query_norm)
        
        # 获取 top-k
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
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
            
            # 相似度权重
            weight = similarity * (1.0 / (i + 1) ** 0.5)
            
            for drug in drugs:
                drug_norm = self.normalize_drug_name(drug)
                drug_scores[drug_norm] += weight
        
        return dict(drug_scores)
    
    def fuse_recommendations(self, 
                            causal_drugs: Dict[str, float],
                            rag_drugs: Dict[str, float],
                            frequency_drugs: Dict[str, float]) -> List[str]:
        """融合推荐"""
        
        # 归一化
        def normalize(scores):
            if not scores:
                return {}
            max_s = max(scores.values())
            return {k: v/max_s for k, v in scores.items()} if max_s > 0 else scores
        
        causal_norm = normalize(causal_drugs)
        rag_norm = normalize(rag_drugs)
        freq_norm = normalize(frequency_drugs)
        
        # 自适应权重
        all_drugs = set(causal_norm.keys()) | set(rag_norm.keys()) | set(freq_norm.keys())
        
        fused_scores = {}
        for drug in all_drugs:
            causal_score = causal_norm.get(drug, 0)
            rag_score = rag_norm.get(drug, 0)
            freq_score = freq_norm.get(drug, 0)
            
            # 动态权重：根据来源数量调整
            sources = sum([1 for s in [causal_score, rag_score, freq_score] if s > 0])
            
            if sources == 3:
                # 三个来源都推荐，权重最高
                fused_score = 0.4 * causal_score + 0.4 * rag_score + 0.2 * freq_score
                fused_score *= 1.5
            elif sources == 2:
                # 两个来源
                fused_score = 0.45 * causal_score + 0.45 * rag_score + 0.1 * freq_score
                fused_score *= 1.2
            else:
                # 单一来源
                fused_score = 0.5 * causal_score + 0.3 * rag_score + 0.2 * freq_score
            
            fused_scores[drug] = fused_score
        
        # 排序并返回
        sorted_drugs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return [drug for drug, score in sorted_drugs[:self.config.max_recommendations]]
    
    def recommend_drugs(self, patient_diagnoses: List[str]) -> Dict:
        """推荐药物（多轮迭代）"""
        
        all_recommendations = []
        
        for round_num in range(self.config.num_rounds):
            # 1. 因果推理
            causal_drugs = self.causal_graph.get_causal_drugs(patient_diagnoses)
            
            # 2. RAG检索
            similar_patients = self.retrieve_similar_patients(patient_diagnoses)
            rag_drugs = self.get_rag_drugs(similar_patients)
            
            # 3. 频率统计
            frequency_drugs = self.drug_frequency.copy()
            
            # 4. 融合
            round_recommendations = self.fuse_recommendations(causal_drugs, rag_drugs, frequency_drugs)
            
            # 5. 多轮扩展
            if round_num > 0 and round_recommendations:
                # 将推荐药物加入诊断（模拟临床推理）
                expanded_diagnoses = patient_diagnoses.copy()
                for drug in round_recommendations[:5]:
                    expanded_diagnoses.append(f"T{drug}")  # T表示治疗
                
                # 扩展检索
                similar_expanded = self.retrieve_similar_patients(expanded_diagnoses, top_k=10)
                rag_expanded = self.get_rag_drugs(similar_expanded)
                
                # 合并
                for drug, score in rag_expanded.items():
                    if drug not in rag_drugs:
                        rag_drugs[drug] = score * 0.5
                    else:
                        rag_drugs[drug] = max(rag_drugs[drug], score * 0.5)
                
                # 重新融合
                round_recommendations = self.fuse_recommendations(causal_drugs, rag_drugs, frequency_drugs)
            
            all_recommendations = round_recommendations
        
        return {
            'recommendations': all_recommendations,
            'method': 'ultimate_fusion_v2'
        }
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估"""
        print("开始终极融合系统评估...")
        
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
            rec_result = self.recommend_drugs(diagnoses)
            predicted = rec_result['recommendations']
            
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
                'fn': fn,
                'gt_count': len(gt_norm),
                'pred_count': len(pred_norm)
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
    parser = argparse.ArgumentParser(description="Ultimate Fusion System v2")
    parser.add_argument("--train_data", type=str, default="real_data_sample/mimic_train.csv")
    parser.add_argument("--test_data", type=str, default="real_data_sample/mimic_test.csv")
    parser.add_argument("--output_file", type=str, default="results/ultimate_fusion_v2_results.json")
    args = parser.parse_args()
    
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    # 加载数据
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data)} 条记录")
    print(f"测试数据: {len(test_data)} 条记录")
    
    # 创建系统
    config = UltimateFusionConfig(
        retrieval_top_k=20,
        similarity_threshold=0.15,
        max_recommendations=20,
        num_rounds=4
    )
    
    system = UltimateFusionSystem(config)
    system.build_index(train_data)
    
    # 评估
    results = system.evaluate(test_data)
    
    # 保存结果
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n终极融合系统评估结果:")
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