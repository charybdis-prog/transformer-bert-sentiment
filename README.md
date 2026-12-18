# DistilBERT Sentiment Analysis

An English sentiment classification application
based on the Transformer architecture.

## Model

- Model: DistilBERT-base-uncased
- Architecture: Transformer Encoder
- Parameters: Approximately 67M
- Encoder Layers: 6
- Attention Heads: 12
- Maximum Sequence Length: 128

## Dataset

- Dataset: SST-2
- Task: Binary Sentiment Classification
- Training Samples: 5000
- Labels: Positive / Negative

## Fine-tuning

- Framework: PyTorch
- Method: Full Fine-tuning
- Epochs: 3
- Learning Rate: 5e-5

## Evaluation Results

| Metric | Score |
|---|---:|
| Accuracy | 87.27% |
| Precision | 87.25% |
| Recall | 87.84% |
| F1 Score | 87.54% |
| ROC-AUC | 0.9506 |

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Streamlit

## Model Repository

https://huggingface.co/odessyues/distilbert_sentiment_model

## Deployment

Deployed using Streamlit Community Cloud.