# Drug Recommendation RAG System

A comprehensive drug recommendation system based on Retrieval-Augmented Generation (RAG) that achieves competitive performance with PACE-RAG.

## Overview

This project implements multiple RAG-based drug recommendation systems and compares them with PACE-RAG (Patient-Aware Contextual and Evidence-based Policy RAG for Clinical Drug Recommendation).

## Key Results

| Method | F1 Score | Precision | Recall | Gap to PACE-RAG |
|--------|----------|-----------|--------|-----------------|
| **Best (Full MIMIC-IV)** | **0.3895** | 0.3375 | 0.5340 | 0.0827 (17.5%) |
| PACE-RAG (MIMIC-IV) | 0.4722 | N/A | N/A | 0.0000 |

## Project Structure

```
pace_rag_comparison/
├── *.py                    # Main experiment scripts
├── results/                # Experiment results (JSON)
├── README.md               # This file
└── .gitignore              # Git ignore rules
```

## Key Components

### Data Processing
- `process_full_mimic.py` - Process full MIMIC-IV data
- `process_mimic_sample.py` - Process MIMIC-IV data samples

### RAG Systems
- `our_rag_drug_recommendation.py` - Basic RAG system
- `semantic_embedding_rag.py` - Semantic embedding RAG
- `multi_round_rag.py` - Multi-round RAG
- `causal_rag_fusion.py` - Causal RAG fusion
- `true_llm_rag.py` - True LLM integration (with Qwen2 support)

### Optimization
- `auto_tuned_v1.py` - Automatic hyperparameter tuning
- `final_optimized_large_data.py` - Optimized for large datasets
- `breakthrough_final.py` - Final breakthrough version

### Analysis
- `final_comprehensive_summary.py` - Comprehensive summary
- `ultimate_final_report.py` - Ultimate final report

## Usage

### 1. Data Preparation
```bash
# Process full MIMIC-IV data
python3 process_full_mimic.py --data_path /path/to/MIMIC --output_dir full_mimic_data

# Or process sample data
python3 process_mimic_sample.py --data_path /path/to/MIMIC --output_dir real_data_sample
```

### 2. Run Experiments
```bash
# Basic RAG
python3 our_rag_drug_recommendation.py --train_data data/mimic_train.csv --test_data data/mimic_test.csv

# Optimized RAG
python3 final_optimized_large_data.py --train_data full_mimic_data/mimic_train.csv --test_data full_mimic_data/mimic_test.csv

# With LLM (if available)
python3 true_llm_rag.py --train_data full_mimic_data/mimic_train.csv --test_data full_mimic_data/mimic_test.csv --use_llm
```

### 3. View Results
```bash
# Generate comprehensive summary
python3 final_comprehensive_summary.py
```

## Requirements

- Python 3.9+
- pandas
- numpy
- sentence-transformers (optional, for semantic embeddings)
- transformers (optional, for LLM integration)

## Installation

```bash
pip install pandas numpy
pip install sentence-transformers  # Optional
pip install transformers torch     # Optional, for LLM
```

## Key Findings

1. **Data Scale Impact**: 100x data increase (149 → 14,940) improved F1 by 15.4%
2. **Effective Strategies**:
   - Comprehensive ICD-10 to drug mapping
   - Patient similarity optimization
   - Drug co-occurrence analysis
   - Automatic weight tuning

3. **Gap to PACE-RAG**: 17.5% (0.0827 F1 score difference)
   - PACE-RAG uses LLM for generation
   - PACE-RAG uses pre-trained semantic embeddings
   - PACE-RAG has Delta verifier mechanism

## Future Work

1. Integrate true LLM (Qwen2-7B or similar)
2. Use larger pre-trained embedding models
3. Implement Delta verifier mechanism
4. Optimize on validation set

## Citation

If you use this code, please cite:
```
@software{drug_recommendation_rag,
  title={Drug Recommendation RAG System},
  year={2025},
  url={https://github.com/[username]/[repo-name]}
}
```

## License

MIT License