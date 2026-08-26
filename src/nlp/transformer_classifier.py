import os
import torch
import numpy as np
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from src.utils.logger import logger

class TransformerClassifier:
    """HuggingFace Transformer (DistilBERT) for fine-grained incident type and severity classification."""

    def __init__(self, model_name: str = "distilbert-base-uncased", num_labels: int = 3):
        self.model_name = model_name
        self.num_labels = num_labels
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.is_fitted = False
        self.label_map = {}

    def fit(self, texts: List[str], labels: List[int], epochs: int = 2) -> None:
        logger.info("Fine-tuning Transformer model (%s) on %d samples...", self.model_name, len(texts))
        
        # Prepare HuggingFace Dataset
        encodings = self.tokenizer(texts, truncation=True, padding=True, max_length=128)
        dataset = Dataset.from_dict({
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "label": labels
        })

        training_args = TrainingArguments(
            output_dir="./tmp_transformer",
            num_train_epochs=epochs,
            per_device_train_batch_size=16,
            logging_steps=10,
            save_strategy="no",
            evaluation_strategy="no",
            learning_rate=2e-5,
            disable_tqdm=True
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset
        )

        trainer.train()
        self.is_fitted = True
        logger.info("Transformer fine-tuning complete.")

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        self.model.eval()
        encodings = self.tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
        encodings = {k: v.to(self.device) for k, v in encodings.items()}
        
        with torch.no_grad():
            outputs = self.model(**encodings)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            
        return probs

    def predict(self, texts: List[str]) -> List[int]:
        probs = self.predict_proba(texts)
        return list(np.argmax(probs, axis=1))

    def save(self, file_path: str) -> None:
        os.makedirs(file_path, exist_ok=True)
        self.model.save_pretrained(file_path)
        self.tokenizer.save_pretrained(file_path)
        logger.info("Saved Transformer model to %s", file_path)
