#!/usr/bin/env python3
"""
集成 LLM 的 RAG 药物推荐系统
使用开源 LLM 进行个性化推荐生成
"""

import json
import re
import ast
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

@dataclass
class LLMIntegratedRAGConfig:
    """LLM 集成 RAG 配置"""
    # 嵌入模型配置
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384
    
    # LLM 配置
    llm_model: str = "microsoft/DialoGPT-small"  # 小型对话模型
    max_new_tokens: int = 150
    temperature: float = 0.7
    top_p: float = 0.9
    
    # 检索配置
    retrieval_top_k: int = 10
    similarity_threshold: float = 0.3
    
    # 生成配置
    max_recommendations: int = 10
    min_confidence: float = 0.1
    
    # 验证配置
    enable_verifier: bool = True
    verifier_threshold: float = 0.5
    
    random_seed: int = 42

class SemanticEmbeddingModel:
    """预训练语义嵌入模型"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.embedding_cache = {}
        
        try:
            from sentence_transformers import SentenceTransformer
            print(f"加载嵌入模型: {model_name}")
            self.model = SentenceTransformer(model_name)
            print(f"嵌入模型加载成功，维度: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            print(f"加载嵌入模型失败: {e}")
            self.model = None
    
    def encode(self, text: str) -> np.ndarray:
        """将文本编码为嵌入向量"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        if self.model is not None:
            embedding = self.model.encode(text, convert_to_numpy=True)
        else:
            embedding = self._fallback_encode(text)
        
        self.embedding_cache[text] = embedding
        return embedding
    
    def encode_batch(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """批量编码"""
        if self.model is not None:
            return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=show_progress)
        else:
            return np.array([self._fallback_encode(text) for text in texts])
    
    def _fallback_encode(self, text: str) -> np.ndarray:
        """备用编码方法"""
        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return np.zeros(384)
        
        np.random.seed(hash(text) % (2**32))
        embedding = np.random.randn(384)
        return embedding / np.linalg.norm(embedding)

class LLMGenerator:
    """LLM 生成器"""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-small"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            print(f"加载 LLM 模型: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            
            # 设置 padding token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            print(f"LLM 模型加载成功")
        except Exception as e:
            print(f"加载 LLM 模型失败: {e}")
            print("使用备用生成方法...")
            self.model = None
    
    def generate_recommendations(self, patient_diagnoses: List[str], 
                               similar_cases: List[Dict],
                               drug_patterns: Dict) -> List[str]:
        """使用 LLM 生成个性化推荐"""
        if self.model is None:
            return self._fallback_generate(patient_diagnoses, similar_cases, drug_patterns)
        
        try:
            # 构建提示词
            prompt = self._build_prompt(patient_diagnoses, similar_cases, drug_patterns)
            
            # 生成推荐
            recommendations = self._generate_with_llm(prompt)
            
            # 解析推荐结果
            parsed_recommendations = self._parse_recommendations(recommendations)
            
            return parsed_recommendations
        except Exception as e:
            print(f"LLM 生成失败: {e}")
            return self._fallback_generate(patient_diagnoses, similar_cases, drug_patterns)
    
    def _build_prompt(self, patient_diagnoses: List[str], 
                     similar_cases: List[Dict],
                     drug_patterns: Dict) -> str:
        """构建 LLM 提示词"""
        # 构建诊断描述
        diagnosis_desc = ", ".join([str(d) for d in patient_diagnoses[:5]])  # 限制长度
        
        # 构建相似病例信息
        similar_cases_desc = []
        for i, case in enumerate(similar_cases[:3], 1):
            drugs = case.get('prescriptions', [])
            if isinstance(drugs, str):
                try:
                    drugs = ast.literal_eval(drugs)
                except:
                    drugs = []
            similar_cases_desc.append(f"Case {i}: {len(drugs)} drugs including {', '.join(drugs[:3])}")
        
        similar_cases_text = "\n".join(similar_cases_desc) if similar_cases_desc else "No similar cases found"
        
        # 构建药物模式信息
        top_drugs = []
        if drug_patterns and 'top_drugs' in drug_patterns:
            for drug, freq in drug_patterns['top_drugs'][:5]:
                top_drugs.append(f"{drug} ({freq:.1%})")
        
        drug_patterns_text = ", ".join(top_drugs) if top_drugs else "No patterns available"
        
        # 构建完整提示词
        prompt = f"""Patient Diagnosis: {diagnosis_desc}

Similar Historical Cases:
{similar_cases_text}

Common Drug Patterns:
{drug_patterns_text}

Based on the patient's diagnosis and similar cases, recommend appropriate medications. 
List 5-10 medications that are commonly used for these conditions.

Recommended Medications:
1."""
        
        return prompt
    
    def _generate_with_llm(self, prompt: str) -> str:
        """使用 LLM 生成文本"""
        import torch
        
        # 编码输入
        inputs = self.tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=150,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # 解码输出
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取生成的部分（去掉提示词）
        if prompt in generated_text:
            generated_text = generated_text[len(prompt):]
        
        return generated_text
    
    def _parse_recommendations(self, generated_text: str) -> List[str]:
        """解析 LLM 生成的推荐"""
        recommendations = []
        
        # 提取药物名称
        lines = generated_text.split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # 移除数字和标点
            line = re.sub(r'^\d+[\.\)\]\s]*', '', line)
            line = re.sub(r'[^a-zA-Z0-9\s\-]', '', line)
            line = line.strip()
            
            if line and len(line) > 2:  # 过滤太短的行
                recommendations.append(line)
        
        # 去重
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            rec_lower = rec.lower()
            if rec_lower not in seen:
                seen.add(rec_lower)
                unique_recommendations.append(rec)
        
        return unique_recommendations[:10]  # 限制数量
    
    def _fallback_generate(self, patient_diagnoses: List[str], 
                          similar_cases: List[Dict],
                          drug_patterns: Dict) -> List[str]:
        """备用生成方法（不使用 LLM）"""
        recommendations = []
        
        # 从药物模式中提取
        if drug_patterns and 'top_drugs' in drug_patterns:
            for drug, freq in drug_patterns['top_drugs']:
                if freq >= 0.1:  # 至少 10% 的相似患者使用
                    recommendations.append(drug)
                if len(recommendations) >= 10:
                    break
        
        # 如果不足，从相似病例中补充
        if len(recommendations) < 5:
            for case in similar_cases:
                drugs = case.get('prescriptions', [])
                if isinstance(drugs, str):
                    try:
                        drugs = ast.literal_eval(drugs)
                    except:
                        drugs = []
                
                for drug in drugs:
                    if drug not in recommendations:
                        recommendations.append(drug)
                    if len(recommendations) >= 10:
                        break
                if len(recommendations) >= 10:
                    break
        
        return recommendations[:10]

class DrugInteractionVerifier:
    """药物相互作用验证器"""
    
    def __init__(self):
        self.interactions = {
            ('warfarin', 'aspirin'): {'severity': 'high', 'effect': 'increased bleeding risk'},
            ('ace_inhibitor', 'arb'): {'severity': 'high', 'effect': 'hyperkalemia risk'},
            ('ssri', 'tramadol'): {'severity': 'high', 'effect': 'serotonin syndrome'},
            ('metformin', 'contrast_dye'): {'severity': 'high', 'effect': 'lactic acidosis'},
            ('statin', 'gemfibrozil'): {'severity': 'medium', 'effect': 'rhabdomyolysis risk'},
            ('digoxin', 'amiodarone'): {'severity': 'medium', 'effect': 'digoxin toxicity'},
            ('lithium', 'nsaid'): {'severity': 'medium', 'effect': 'lithium toxicity'},
            ('methotrexate', 'nsaid'): {'severity': 'high', 'effect': 'methotrexate toxicity'},
        }
        
        self.drug_classes = {
            'ace_inhibitor': ['lisinopril', 'enalapril', 'ramipril', 'benazepril'],
            'arb': ['losartan', 'valsartan', 'irbesartan', 'candesartan'],
            'ssri': ['sertraline', 'fluoxetine', 'paroxetine', 'citalopram', 'escitalopram'],
            'statin': ['atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin'],
            'ppi': ['omeprazole', 'pantoprazole', 'esomeprazole', 'lansoprazole'],
            'nsaid': ['ibuprofen', 'naproxen', 'diclofenac', 'celecoxib'],
            'beta_blocker': ['metoprolol', 'atenolol', 'propranolol', 'carvedilol'],
            'calcium_channel_blocker': ['amlodipine', 'nifedipine', 'diltiazem', 'verapamil'],
            'diuretic': ['hydrochlorothiazide', 'furosemide', 'spironolactone', 'triamterene'],
            'opioid': ['tramadol', 'oxycodone', 'hydrocodone', 'morphine']
        }
    
    def verify_prescription(self, drug_list: List[str]) -> Dict:
        """验证处方合理性"""
        warnings = []
        drug_lower = [d.lower() for d in drug_list]
        
        # 检查药物相互作用
        for (drug1, drug2), interaction in self.interactions.items():
            if drug1 in drug_lower and drug2 in drug_lower:
                warnings.append({
                    'type': 'drug_interaction',
                    'drugs': [drug1, drug2],
                    'severity': interaction['severity'],
                    'effect': interaction['effect']
                })
        
        # 检查重复用药
        drug_counts = Counter(drug_lower)
        for drug, count in drug_counts.items():
            if count > 1:
                warnings.append({
                    'type': 'duplicate_drug',
                    'drug': drug,
                    'count': count
                })
        
        # 计算合理性分数
        if not warnings:
            score = 1.0
        else:
            penalty = sum(0.3 if w['severity'] == 'high' else 0.2 for w in warnings)
            score = max(0, 1.0 - penalty)
        
        return {
            'warnings': warnings,
            'rationality_score': score,
            'is_rational': score >= 0.7
        }

class LLMIntegratedRAGDrugRecommender:
    """集成 LLM 的 RAG 药物推荐系统"""
    
    def __init__(self, config: LLMIntegratedRAGConfig):
        self.config = config
        self.embedding_model = SemanticEmbeddingModel(config.embedding_model)
        self.llm_generator = LLMGenerator(config.llm_model)
        self.verifier = DrugInteractionVerifier()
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
    
    def prepare_text_for_embedding(self, diagnoses: List[str]) -> str:
        """准备用于嵌入的文本"""
        diagnosis_texts = []
        for diag in diagnoses:
            diag_str = str(diag)
            if diag_str.startswith('I'):
                diagnosis_texts.append(f"cardiovascular {diag_str}")
            elif diag_str.startswith('E'):
                diagnosis_texts.append(f"endocrine {diag_str}")
            elif diag_str.startswith('J'):
                diagnosis_texts.append(f"respiratory {diag_str}")
            elif diag_str.startswith('K'):
                diagnosis_texts.append(f"gastrointestinal {diag_str}")
            elif diag_str.startswith('N'):
                diagnosis_texts.append(f"genitourinary {diag_str}")
            elif diag_str.startswith('C'):
                diagnosis_texts.append(f"neoplasm {diag_str}")
            elif diag_str.startswith('F'):
                diagnosis_texts.append(f"mental {diag_str}")
            elif diag_str.startswith('G'):
                diagnosis_texts.append(f"neurological {diag_str}")
            elif diag_str.startswith('M'):
                diagnosis_texts.append(f"musculoskeletal {diag_str}")
            else:
                diagnosis_texts.append(f"condition {diag_str}")
        
        return " ".join(diagnosis_texts)
    
    def build_index(self, train_data: pd.DataFrame):
        """构建检索索引"""
        print("构建 LLM 集成 RAG 索引...")
        self.train_data = train_data
        
        # 准备诊断文本
        diagnosis_texts = []
        for idx, row in train_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            text = self.prepare_text_for_embedding(diagnoses)
            diagnosis_texts.append(text)
            
            # 保存患者-药物映射
            drugs = self.parse_list_cell(row['prescriptions'])
            patient_id = f"{row['subject_id']}_{row['hadm_id']}"
            self.patient_drug_map[patient_id] = drugs
        
        # 批量编码
        print("编码诊断文本...")
        self.train_embeddings = self.embedding_model.encode_batch(diagnosis_texts, show_progress=True)
        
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
        
        # 准备查询文本
        query_text = self.prepare_text_for_embedding(query_diagnoses)
        
        # 编码查询
        query_embedding = self.embedding_model.encode(query_text)
        
        # 计算余弦相似度
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        train_norms = self.train_embeddings / np.linalg.norm(self.train_embeddings, axis=1, keepdims=True)
        similarities = np.dot(train_norms, query_norm)
        
        # 获取 top-k 相似患者
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        similar_patients = []
        for idx in top_indices:
            if similarities[idx] >= self.config.similarity_threshold:
                patient_data = self.train_data.iloc[idx].to_dict()
                patient_data['similarity'] = float(similarities[idx])
                similar_patients.append(patient_data)
        
        return similar_patients
    
    def analyze_drug_patterns(self, similar_patients: List[Dict]) -> Dict:
        """分析药物模式"""
        drug_counts = {}
        total_patients = len(similar_patients)
        
        for patient in similar_patients:
            drugs = self.parse_list_cell(patient.get('prescriptions', []))
            for drug in drugs:
                drug_norm = self.normalize_drug_name(drug)
                drug_counts[drug_norm] = drug_counts.get(drug_norm, 0) + 1
        
        drug_frequencies = {drug: count/total_patients for drug, count in drug_counts.items()}
        sorted_drugs = sorted(drug_frequencies.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'drug_frequencies': drug_frequencies,
            'top_drugs': sorted_drugs[:20],
            'total_patients': total_patients
        }
    
    def recommend_drugs(self, patient_diagnoses: List[str]) -> Dict:
        """为患者推荐药物"""
        # 1. 检索相似患者
        similar_patients = self.retrieve_similar_patients(patient_diagnoses)
        
        if not similar_patients:
            sorted_drugs = sorted(self.drug_frequency.items(), key=lambda x: x[1], reverse=True)
            recommendations = [drug for drug, _ in sorted_drugs[:self.config.max_recommendations]]
            verification = self.verifier.verify_prescription(recommendations)
            
            return {
                'recommendations': recommendations,
                'similar_patients': [],
                'drug_patterns': {},
                'verification': verification,
                'method': 'frequency_based'
            }
        
        # 2. 分析药物模式
        drug_patterns = self.analyze_drug_patterns(similar_patients)
        
        # 3. 使用 LLM 生成个性化推荐
        llm_recommendations = self.llm_generator.generate_recommendations(
            patient_diagnoses, similar_patients, drug_patterns
        )
        
        # 4. 验证推荐
        if self.config.enable_verifier:
            verification = self.verifier.verify_prescription(llm_recommendations)
        else:
            verification = {'rationality_score': 1.0, 'warnings': []}
        
        return {
            'recommendations': llm_recommendations,
            'similar_patients': [p.get('index', i) for i, p in enumerate(similar_patients[:5])],
            'drug_patterns': drug_patterns,
            'verification': verification,
            'method': 'llm_integrated'
        }
    
    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """评估模型性能"""
        print("开始 LLM 集成 RAG 评估...")
        
        all_f1 = []
        all_precision = []
        all_recall = []
        all_rationality_scores = []
        
        results = []
        
        for idx, row in test_data.iterrows():
            diagnoses = self.parse_list_cell(row['diagnoses'])
            ground_truth = self.parse_list_cell(row['prescriptions'])
            
            if not ground_truth:
                continue
            
            # 推荐药物
            recommendation_result = self.recommend_drugs(diagnoses)
            predicted = recommendation_result['recommendations']
            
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
            
            rationality_score = recommendation_result['verification']['rationality_score']
            all_rationality_scores.append(rationality_score)
            
            results.append({
                'subject_id': row['subject_id'],
                'hadm_id': row['hadm_id'],
                'diagnoses': diagnoses,
                'ground_truth': ground_truth,
                'predicted': predicted,
                'f1': f1,
                'precision': precision,
                'recall': recall,
                'rationality_score': rationality_score,
                'method': recommendation_result['method']
            })
        
        # 计算宏平均
        macro_f1 = np.mean(all_f1) if all_f1 else 0.0
        macro_precision = np.mean(all_precision) if all_precision else 0.0
        macro_recall = np.mean(all_recall) if all_recall else 0.0
        avg_rationality = np.mean(all_rationality_scores) if all_rationality_scores else 0.0
        
        summary = {
            'num_samples': len(results),
            'macro_f1': round(macro_f1, 4),
            'macro_precision': round(macro_precision, 4),
            'macro_recall': round(macro_recall, 4),
            'avg_rationality_score': round(avg_rationality, 4),
            'results': results
        }
        
        return summary

def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description="LLM Integrated RAG Drug Recommendation System")
    parser.add_argument("--train_data", type=str, default="real_data_sample/mimic_train.csv", help="训练数据路径")
    parser.add_argument("--test_data", type=str, default="real_data_sample/mimic_test.csv", help="测试数据路径")
    parser.add_argument("--output_file", type=str, default="results/llm_integrated_rag_results.json", help="输出文件路径")
    parser.add_argument("--llm_model", type=str, default="microsoft/DialoGPT-small", help="LLM 模型")
    parser.add_argument("--embedding_model", type=str, default="all-MiniLM-L6-v2", help="嵌入模型")
    args = parser.parse_args()
    
    # 创建输出目录
    Path(args.output_file).parent.mkdir(exist_ok=True)
    
    # 加载数据
    print("加载数据...")
    train_data = pd.read_csv(args.train_data)
    test_data = pd.read_csv(args.test_data)
    
    print(f"训练数据: {len(train_data)} 条记录")
    print(f"测试数据: {len(test_data)} 条记录")
    
    # 创建配置
    config = LLMIntegratedRAGConfig(
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
        retrieval_top_k=10,
        enable_verifier=True,
        random_seed=42
    )
    
    # 创建推荐系统
    recommender = LLMIntegratedRAGDrugRecommender(config)
    
    # 构建索引
    recommender.build_index(train_data)
    
    # 评估
    results = recommender.evaluate(test_data)
    
    # 保存结果
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nLLM 集成 RAG 评估结果:")
    print(f"样本数: {results['num_samples']}")
    print(f"宏平均 F1: {results['macro_f1']:.4f}")
    print(f"宏平均 Precision: {results['macro_precision']:.4f}")
    print(f"宏平均 Recall: {results['macro_recall']:.4f}")
    print(f"平均合理性分数: {results['avg_rationality_score']:.4f}")
    print(f"\n结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()