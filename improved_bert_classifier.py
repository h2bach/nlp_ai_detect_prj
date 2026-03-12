#!/usr/bin/env python3
"""
Improved BERT Classifier with Cross-Validation and Early Stopping
Addresses overfitting issues in the original implementation
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score, precision_recall_curve, auc
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding
)
from datasets import Dataset as HFDataset
import warnings
warnings.filterwarnings('ignore')

class ImprovedTextDataset(Dataset):
    """Custom PyTorch Dataset with better memory management"""
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def compute_metrics(eval_pred):
    """Enhanced metrics computation with ROC-AUC"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted'
    )
    
    # Get probabilities for ROC-AUC
    probs = torch.softmax(torch.tensor(eval_pred[0]), dim=-1)[:, 1].numpy()
    roc_auc = roc_auc_score(labels, probs)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'roc_auc': roc_auc
    }

class ImprovedBERTClassifier:
    def __init__(self, model_name="vinai/phobert-base", max_length=512):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
    def create_trainer(self, train_dataset, eval_dataset, output_dir, fold_num=None):
        """Create trainer with early stopping and better hyperparameters"""
        
        # Adjust batch size based on available GPU memory
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            if gpu_memory >= 15:  # High-end GPU
                batch_size = 16
                grad_accum = 2
            elif gpu_memory >= 10:  # Mid-range GPU
                batch_size = 8
                grad_accum = 4
            else:  # Lower-end GPU
                batch_size = 4
                grad_accum = 8
        else:
            batch_size = 4
            grad_accum = 4
        
        suffix = f"_fold_{fold_num}" if fold_num is not None else ""
        
        training_args = TrainingArguments(
            output_dir=f'{output_dir}{suffix}',
            num_train_epochs=5,  # Increased epochs with early stopping
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            warmup_steps=100,
            weight_decay=0.01,
            logging_steps=50,
            eval_strategy="steps",
            eval_steps=200,
            save_strategy="steps",
            save_steps=200,
            load_best_model_at_end=True,
            metric_for_best_model="eval_f1",
            greater_is_better=True,
            dataloader_pin_memory=torch.cuda.is_available(),
            gradient_accumulation_steps=grad_accum,
            learning_rate=1e-5,  # Lower learning rate to prevent overfitting
            fp16=torch.cuda.is_available(),
            report_to=[],  # Disable wandb/tensorboard for cleaner output
            seed=42
        )
        
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, 
            num_labels=2,
            ignore_mismatched_sizes=True
        )
        
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # Add early stopping callback
        early_stopping = EarlyStoppingCallback(early_stopping_patience=3)
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[early_stopping]
        )
        
        return trainer
    
    def train_with_cv(self, texts, labels, n_folds=5, output_dir='./cv_results'):
        """Train model using k-fold cross-validation"""
        print(f"Starting {n_folds}-fold cross-validation...")
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
            print(f"\n{'='*50}")
            print(f"FOLD {fold + 1}/{n_folds}")
            print(f"{'='*50}")
            
            # Split data
            train_texts = [texts[i] for i in train_idx]
            train_labels = [labels[i] for i in train_idx]
            val_texts = [texts[i] for i in val_idx]
            val_labels = [labels[i] for i in val_idx]
            
            # Create datasets
            train_dataset = ImprovedTextDataset(train_texts, train_labels, self.tokenizer, self.max_length)
            val_dataset = ImprovedTextDataset(val_texts, val_labels, self.tokenizer, self.max_length)
            
            # Create trainer
            trainer = self.create_trainer(train_dataset, val_dataset, output_dir, fold+1)
            
            # Train
            print(f"Training fold {fold + 1}...")
            trainer.train()
            
            # Evaluate
            eval_results = trainer.evaluate()
            print(f"Fold {fold + 1} results: {eval_results}")
            
            fold_results.append({
                'fold': fold + 1,
                'eval_loss': eval_results['eval_loss'],
                'eval_accuracy': eval_results['eval_accuracy'],
                'eval_f1': eval_results['eval_f1'],
                'eval_precision': eval_results['eval_precision'],
                'eval_recall': eval_results['eval_recall'],
                'eval_roc_auc': eval_results['eval_roc_auc']
            })
            
            # Clean up GPU memory
            del trainer.model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Calculate mean and std of metrics
        results_df = pd.DataFrame(fold_results)
        mean_results = results_df.mean()
        std_results = results_df.std()
        
        print(f"\n{'='*50}")
        print("CROSS-VALIDATION RESULTS")
        print(f"{'='*50}")
        for metric in ['eval_loss', 'eval_accuracy', 'eval_f1', 'eval_precision', 'eval_recall', 'eval_roc_auc']:
            print(f"{metric}: {mean_results[metric]:.4f} ± {std_results[metric]:.4f}")
        
        return results_df, mean_results, std_results
    
    def train_final_model(self, texts, labels, output_dir='./final_model'):
        """Train final model on all data"""
        print("Training final model on all data...")
        
        # Create dataset
        dataset = ImprovedTextDataset(texts, labels, self.tokenizer, self.max_length)
        
        # Split for evaluation (80/20)
        from sklearn.model_selection import train_test_split
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        train_dataset = ImprovedTextDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        val_dataset = ImprovedTextDataset(val_texts, val_labels, self.tokenizer, self.max_length)
        
        # Create trainer
        trainer = self.create_trainer(train_dataset, val_dataset, output_dir)
        
        # Train
        trainer.train()
        
        # Final evaluation
        eval_results = trainer.evaluate()
        print(f"Final model results: {eval_results}")
        
        # Save model
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        return trainer, eval_results

if __name__ == "__main__":
    # Example usage
    print("Improved BERT Classifier for AI Text Detection")
    print("=" * 50)
