"""
AutoML NLP Module
LSTM/BiLSTM text classifiers, Transformer text encoder, HuggingFace BERT/RoBERTa/DistilBERT.
All models share a common fit/predict interface for seamless integration.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple, Union
import logging
import warnings
import re

from automl.core import logger

warnings.filterwarnings('ignore')

# ─── Optional library guards ─────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
except ImportError:
    HAS_TORCH = False
    DEVICE = None

try:
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        BertTokenizer, BertForSequenceClassification,
        RobertaTokenizer, RobertaForSequenceClassification,
        DistilBertTokenizer, DistilBertForSequenceClassification,
        Trainer, TrainingArguments
    )
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


# ==================== TOKENIZER UTILITIES ====================

class SimpleVocab:
    """Simple character/word-level vocabulary builder."""

    def __init__(self, mode: str = 'word', max_vocab: int = 10000):
        self.mode = mode
        self.max_vocab = max_vocab
        self.word2idx: Dict[str, int] = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word: Dict[int, str] = {0: '<PAD>', 1: '<UNK>'}
        self._fitted = False

    def _tokenize(self, text: str) -> List[str]:
        text = re.sub(r'[^\w\s]', '', text.lower())
        return text.split() if self.mode == 'word' else list(text)

    def fit(self, texts: List[str]) -> 'SimpleVocab':
        from collections import Counter
        all_tokens: List[str] = []
        for t in texts:
            all_tokens.extend(self._tokenize(str(t)))
        most_common = Counter(all_tokens).most_common(self.max_vocab - 2)
        for word, _ in most_common:
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
        self._fitted = True
        return self

    def encode(self, text: str, max_len: int = 128) -> List[int]:
        tokens = self._tokenize(str(text))[:max_len]
        ids = [self.word2idx.get(t, 1) for t in tokens]
        ids += [0] * (max_len - len(ids))
        return ids

    def encode_batch(self, texts: List[str], max_len: int = 128) -> np.ndarray:
        return np.array([self.encode(t, max_len) for t in texts])

    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)


# ==================== PYTORCH NLP DATASETS ====================

class TextDataset(Dataset):
    """PyTorch Dataset for tokenized text."""
    def __init__(self, input_ids: np.ndarray, labels: np.ndarray):
        self.input_ids = torch.LongTensor(input_ids)
        self.labels = torch.LongTensor(labels.astype(np.int64))

    def __len__(self): return len(self.input_ids)
    def __getitem__(self, idx): return self.input_ids[idx], self.labels[idx]


# ==================== BASE NLP MODEL ====================

class BaseNLPModel:
    """Base interface for all NLP classifiers."""

    def __init__(self, name: str, n_classes: int = 2):
        self.name = name
        self.n_classes = n_classes
        self.is_fitted = False
        self.logger = logger
        self.vocab: Optional[SimpleVocab] = None

    def fit(self, texts: List[str], labels: np.ndarray, **kwargs) -> 'BaseNLPModel':
        raise NotImplementedError

    def predict(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def score(self, texts: List[str], labels: np.ndarray) -> float:
        preds = self.predict(texts)
        return float((preds == labels).mean())


# ==================== LSTM TEXT CLASSIFIER ====================

class LSTMTextClassifier(BaseNLPModel):
    """LSTM-based text classifier."""

    def __init__(self, n_classes: int = 2, max_vocab: int = 10000,
                 embed_dim: int = 128, hidden_dim: int = 256,
                 n_layers: int = 2, dropout: float = 0.3,
                 max_len: int = 128, epochs: int = 10,
                 batch_size: int = 64, lr: float = 1e-3):
        super().__init__('lstm_text_classifier', n_classes)
        if not HAS_TORCH:
            raise ImportError("PyTorch required for LSTMTextClassifier")
        self.max_vocab = max_vocab
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.max_len = max_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self._model = None

    def _build_model(self, vocab_size: int):
        class LSTMClassifier(nn.Module):
            def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers, dropout, n_classes):
                super().__init__()
                self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True,
                                    dropout=dropout if n_layers > 1 else 0, bidirectional=False)
                self.drop = nn.Dropout(dropout)
                self.fc = nn.Linear(hidden_dim, n_classes)

            def forward(self, x):
                x = self.embed(x)
                _, (h, _) = self.lstm(x)
                return self.fc(self.drop(h[-1]))

        return LSTMClassifier(vocab_size, self.embed_dim, self.hidden_dim,
                              self.n_layers, self.dropout, self.n_classes).to(DEVICE)

    def fit(self, texts: List[str], labels: np.ndarray, **kwargs) -> 'LSTMTextClassifier':
        self.vocab = SimpleVocab(max_vocab=self.max_vocab)
        self.vocab.fit(texts)

        X = self.vocab.encode_batch(texts, self.max_len)
        y = labels.astype(np.int64)

        self._model = self._build_model(self.vocab.vocab_size)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        dataset = TextDataset(X, y)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._model.train()
        for epoch in range(self.epochs):
            total_loss, correct, total = 0.0, 0, 0
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                out = self._model(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                correct += (out.argmax(1) == yb).sum().item()
                total += len(yb)
            acc = correct / total
            if (epoch + 1) % 5 == 0 or epoch == 0:
                self.logger.info(f"  [LSTM Text] Epoch {epoch+1}/{self.epochs} | Loss: {total_loss/len(loader):.4f} | Acc: {acc:.4f}")

        self._model.eval()
        self.is_fitted = True
        return self

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        X = self.vocab.encode_batch(texts, self.max_len)
        dataset = TextDataset(X, np.zeros(len(X), dtype=np.int64))
        loader = DataLoader(dataset, batch_size=self.batch_size)
        all_probs = []
        self._model.eval()
        with torch.no_grad():
            for xb, _ in loader:
                xb = xb.to(DEVICE)
                out = torch.softmax(self._model(xb), dim=-1)
                all_probs.append(out.cpu().numpy())
        return np.vstack(all_probs)

    def predict(self, texts: List[str]) -> np.ndarray:
        return self.predict_proba(texts).argmax(axis=1)


class BiLSTMTextClassifier(LSTMTextClassifier):
    """Bidirectional LSTM text classifier."""

    def __init__(self, n_classes: int = 2, max_vocab: int = 10000,
                 embed_dim: int = 128, hidden_dim: int = 256,
                 n_layers: int = 2, dropout: float = 0.3,
                 max_len: int = 128, epochs: int = 10,
                 batch_size: int = 64, lr: float = 1e-3):
        super().__init__(n_classes, max_vocab, embed_dim, hidden_dim,
                         n_layers, dropout, max_len, epochs, batch_size, lr)
        self.name = 'bilstm_text_classifier'

    def _build_model(self, vocab_size: int):
        class BiLSTMClassifier(nn.Module):
            def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers, dropout, n_classes):
                super().__init__()
                self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True,
                                    dropout=dropout if n_layers > 1 else 0, bidirectional=True)
                self.drop = nn.Dropout(dropout)
                self.fc = nn.Linear(hidden_dim * 2, n_classes)

            def forward(self, x):
                x = self.embed(x)
                _, (h, _) = self.lstm(x)
                h_cat = torch.cat([h[-2], h[-1]], dim=1)
                return self.fc(self.drop(h_cat))

        return BiLSTMClassifier(vocab_size, self.embed_dim, self.hidden_dim,
                                self.n_layers, self.dropout, self.n_classes).to(DEVICE)


class TransformerTextClassifier(LSTMTextClassifier):
    """Transformer encoder-based text classifier."""

    def __init__(self, n_classes: int = 2, max_vocab: int = 10000,
                 embed_dim: int = 128, n_heads: int = 4, n_layers: int = 3,
                 dropout: float = 0.1, max_len: int = 128, epochs: int = 10,
                 batch_size: int = 64, lr: float = 1e-3):
        super().__init__(n_classes, max_vocab, embed_dim, 256,
                         n_layers, dropout, max_len, epochs, batch_size, lr)
        self.name = 'transformer_text_classifier'
        self.n_heads = n_heads

    def _build_model(self, vocab_size: int):
        n_heads = self.n_heads
        embed_dim = self.embed_dim
        n_layers = self.n_layers
        dropout = self.dropout
        n_classes = self.n_classes
        max_len = self.max_len

        class TransformerClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.pos_embed = nn.Embedding(max_len, embed_dim)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 4,
                    dropout=dropout, batch_first=True
                )
                self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
                self.norm = nn.LayerNorm(embed_dim)
                self.fc = nn.Linear(embed_dim, n_classes)

            def forward(self, x):
                B, T = x.shape
                pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
                x = self.embed(x) + self.pos_embed(pos)
                pad_mask = (x.sum(-1) == 0)
                x = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))
                return self.fc(x.mean(1))

        return TransformerClassifier().to(DEVICE)


# ==================== HUGGINGFACE CLASSIFIERS ====================

class HuggingFaceClassifier(BaseNLPModel):
    """HuggingFace fine-tunable classifier (BERT/RoBERTa/DistilBERT/AutoModel)."""

    MODEL_MAP = {
        'bert': 'bert-base-uncased',
        'roberta': 'roberta-base',
        'distilbert': 'distilbert-base-uncased',
    }

    def __init__(self, model_name: str = 'distilbert', n_classes: int = 2,
                 max_len: int = 128, epochs: int = 3, batch_size: int = 16,
                 lr: float = 2e-5):
        super().__init__(f'hf_{model_name}', n_classes)
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers not installed. Run: pip install transformers")
        if not HAS_TORCH:
            raise ImportError("PyTorch required for HuggingFaceClassifier")
        self.hf_model_name = self.MODEL_MAP.get(model_name, model_name)
        self.max_len = max_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self._tokenizer = None
        self._model = None

    def fit(self, texts: List[str], labels: np.ndarray, **kwargs) -> 'HuggingFaceClassifier':
        self.logger.info(f"[HF] Loading {self.hf_model_name}...")
        self._tokenizer = AutoTokenizer.from_pretrained(self.hf_model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.hf_model_name, num_labels=self.n_classes
        ).to(DEVICE)

        class HFDataset(Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels

            def __len__(self): return len(self.labels)

            def __getitem__(self, idx):
                item = {k: v[idx] for k, v in self.encodings.items()}
                item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
                return item

        encodings = self._tokenizer(
            list(texts), truncation=True, padding=True,
            max_length=self.max_len, return_tensors='pt'
        )
        # Convert to list of per-sample tensors
        enc_list = {k: v for k, v in encodings.items()}
        dataset = HFDataset(enc_list, labels.astype(np.int64))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        self._model.train()
        for epoch in range(self.epochs):
            total_loss, correct, total = 0.0, 0, 0
            for batch in loader:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                lbls = batch['labels'].to(DEVICE)
                optimizer.zero_grad()
                out = self._model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(out.logits, lbls)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                correct += (out.logits.argmax(1) == lbls).sum().item()
                total += len(lbls)
            acc = correct / total
            self.logger.info(f"  [HF {self.hf_model_name}] Epoch {epoch+1}/{self.epochs} | Loss: {total_loss/len(loader):.4f} | Acc: {acc:.4f}")

        self._model.eval()
        self.is_fitted = True
        return self

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        all_probs = []
        self._model.eval()
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            enc = self._tokenizer(
                batch_texts, truncation=True, padding=True,
                max_length=self.max_len, return_tensors='pt'
            )
            with torch.no_grad():
                out = self._model(**{k: v.to(DEVICE) for k, v in enc.items()})
                probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
        return np.vstack(all_probs)

    def predict(self, texts: List[str]) -> np.ndarray:
        return self.predict_proba(texts).argmax(axis=1)


# ==================== NLP MODEL FACTORY ====================

class NLPModelFactory:
    """Registry of all NLP classifiers."""

    @staticmethod
    def get_pytorch_models(n_classes: int = 2) -> Dict[str, BaseNLPModel]:
        """Get PyTorch-based NLP models."""
        models: Dict[str, BaseNLPModel] = {}
        if HAS_TORCH:
            models['lstm_text'] = LSTMTextClassifier(n_classes=n_classes)
            models['bilstm_text'] = BiLSTMTextClassifier(n_classes=n_classes)
            models['transformer_text'] = TransformerTextClassifier(n_classes=n_classes)
        return models

    @staticmethod
    def get_hf_models(n_classes: int = 2) -> Dict[str, BaseNLPModel]:
        """Get HuggingFace NLP models."""
        models: Dict[str, BaseNLPModel] = {}
        if HAS_TRANSFORMERS and HAS_TORCH:
            models['distilbert'] = HuggingFaceClassifier('distilbert', n_classes=n_classes)
            models['bert'] = HuggingFaceClassifier('bert', n_classes=n_classes)
            models['roberta'] = HuggingFaceClassifier('roberta', n_classes=n_classes)
        return models

    @staticmethod
    def get_all_models(n_classes: int = 2) -> Dict[str, BaseNLPModel]:
        """Get all available NLP models."""
        models: Dict[str, BaseNLPModel] = {}
        models.update(NLPModelFactory.get_pytorch_models(n_classes))
        models.update(NLPModelFactory.get_hf_models(n_classes))
        return models

    @staticmethod
    def get_available_summary() -> Dict[str, Any]:
        return {
            'pytorch_nlp_available': HAS_TORCH,
            'huggingface_available': HAS_TRANSFORMERS and HAS_TORCH,
            'pytorch_models': ['lstm_text', 'bilstm_text', 'transformer_text'] if HAS_TORCH else [],
            'hf_models': ['distilbert', 'bert', 'roberta'] if (HAS_TRANSFORMERS and HAS_TORCH) else [],
        }


# ==================== SKLEARN BASELINE NLP ====================

class TFIDFClassifier(BaseNLPModel):
    """TF-IDF + Logistic Regression baseline NLP classifier (no deep learning needed)."""

    def __init__(self, n_classes: int = 2, max_features: int = 20000,
                 ngram_range: Tuple[int, int] = (1, 2), C: float = 1.0):
        super().__init__('tfidf_logreg', n_classes)
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.C = C
        self._pipeline = None

    def fit(self, texts: List[str], labels: np.ndarray, **kwargs) -> 'TFIDFClassifier':
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        self._pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=self.max_features, ngram_range=self.ngram_range)),
            ('clf', LogisticRegression(C=self.C, random_state=42, max_iter=2000, n_jobs=-1))
        ])
        self._pipeline.fit(texts, labels)
        self.is_fitted = True
        return self

    def predict(self, texts: List[str]) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        return self._pipeline.predict(texts)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        return self._pipeline.predict_proba(texts)

    def score(self, texts: List[str], labels: np.ndarray) -> float:
        return float(self._pipeline.score(texts, labels))
