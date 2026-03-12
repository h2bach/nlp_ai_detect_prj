#!/usr/bin/env python3
"""
Hybrid Model Weight Optimization using Grid Search and Optuna
Finds optimal weights for combining BERT and DetectGPT predictions
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_val_split
import optuna
from typing import List, Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class HybridOptimizer:
    """
    Optimize hybrid model weights using grid search and Bayesian optimization
    """
    
    def __init__(self, bert_predictions: np.ndarray, detectgpt_scores: np.ndarray, y_true: np.ndarray):
        """
        Initialize optimizer with predictions from both models
        
        Args:
            bert_predictions: BERT model predictions (probabilities or logits)
            detectgpt_scores: DetectGPT scores
            y_true: True labels
        """
        self.bert_preds = self._normalize_scores(bert_predictions)
        self.detectgpt_preds = self._normalize_scores(detectgpt_scores)
        self.y_true = y_true
        
        # Split for validation
        self.train_bert, self.val_bert, self.train_detectgpt, self.val_detectgpt, \
        self.train_y, self.val_y = train_val_split(
            self.bert_preds, self.detectgpt_preds, y_true, test_size=0.2, random_state=42
        )
        
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores to [0,1] range"""
        if len(scores.shape) > 1:
            # If probabilities, take positive class
            scores = scores[:, 1] if scores.shape[1] == 2 else scores[:, 0]
        
        # Min-max normalization
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        return scores
    
    def grid_search_weights(self, bert_weights: List[float] = None, detectgpt_weights: List[float] = None) -> Dict[str, Any]:
        """
        Perform grid search for optimal weights
        """
        if bert_weights is None:
            bert_weights = np.arange(0.1, 1.0, 0.1)
        
        if detectgpt_weights is None:
            detectgpt_weights = np.arange(0.1, 1.0, 0.1)
        
        best_score = 0
        best_weights = None
        results = []
        
        print("Performing grid search for optimal weights...")
        
        for bert_w in bert_weights:
            for detectgpt_w in detectgpt_weights:
                # Normalize weights to sum to 1
                total = bert_w + detectgpt_w
                bert_w_norm = bert_w / total
                detectgpt_w_norm = detectgpt_w / total
                
                # Calculate hybrid predictions
                hybrid_preds = bert_w_norm * self.val_bert + detectgpt_w_norm * self.val_detectgpt
                
                # Convert to binary predictions
                hybrid_binary = (hybrid_preds > 0.5).astype(int)
                
                # Calculate metrics
                accuracy = accuracy_score(self.val_y, hybrid_binary)
                f1 = f1_score(self.val_y, hybrid_binary, average='weighted')
                roc_auc = roc_auc_score(self.val_y, hybrid_preds)
                
                # Combined score (you can adjust this weighting)
                combined_score = 0.4 * accuracy + 0.4 * f1 + 0.2 * roc_auc
                
                results.append({
                    'bert_weight': bert_w_norm,
                    'detectgpt_weight': detectgpt_w_norm,
                    'accuracy': accuracy,
                    'f1': f1,
                    'roc_auc': roc_auc,
                    'combined_score': combined_score
                })
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_weights = {
                        'bert_weight': bert_w_norm,
                        'detectgpt_weight': detectgpt_w_norm,
                        'accuracy': accuracy,
                        'f1': f1,
                        'roc_auc': roc_auc
                    }
        
        results_df = pd.DataFrame(results)
        
        print(f"Best weights found: {best_weights}")
        print(f"Best combined score: {best_score:.4f}")
        
        return {
            'best_weights': best_weights,
            'best_score': best_score,
            'all_results': results_df
        }
    
    def optuna_optimization(self, n_trials: int = 100) -> Dict[str, Any]:
        """
        Use Optuna for Bayesian optimization of weights
        """
        def objective(trial):
            # Suggest weights (they will be normalized to sum to 1)
            bert_weight = trial.suggest_float('bert_weight', 0.1, 0.9)
            detectgpt_weight = trial.suggest_float('detectgpt_weight', 0.1, 0.9)
            
            # Normalize weights
            total = bert_weight + detectgpt_weight
            bert_w_norm = bert_weight / total
            detectgpt_w_norm = detectgpt_weight / total
            
            # Calculate hybrid predictions
            hybrid_preds = bert_w_norm * self.val_bert + detectgpt_w_norm * self.val_detectgpt
            
            # Convert to binary predictions
            hybrid_binary = (hybrid_preds > 0.5).astype(int)
            
            # Calculate metrics
            accuracy = accuracy_score(self.val_y, hybrid_binary)
            f1 = f1_score(self.val_y, hybrid_binary, average='weighted')
            roc_auc = roc_auc_score(self.val_y, hybrid_preds)
            
            # Combined score to maximize
            combined_score = 0.4 * accuracy + 0.4 * f1 + 0.2 * roc_auc
            
            # Report intermediate results
            trial.report(combined_score, trial.number)
            
            # Prune bad trials
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
            
            return combined_score
        
        # Create study
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
        
        print(f"Starting Optuna optimization with {n_trials} trials...")
        
        # Optimize
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        # Get best results
        best_trial = study.best_trial
        best_weights = {
            'bert_weight': best_trial.params['bert_weight'],
            'detectgpt_weight': best_trial.params['detectgpt_weight']
        }
        
        # Normalize best weights
        total = sum(best_weights.values())
        best_weights = {k: v/total for k, v in best_weights.items()}
        
        # Calculate final metrics with best weights
        hybrid_preds = best_weights['bert_weight'] * self.val_bert + best_weights['detectgpt_weight'] * self.val_detectgpt
        hybrid_binary = (hybrid_preds > 0.5).astype(int)
        
        final_metrics = {
            'accuracy': accuracy_score(self.val_y, hybrid_binary),
            'f1': f1_score(self.val_y, hybrid_binary, average='weighted'),
            'roc_auc': roc_auc_score(self.val_y, hybrid_preds)
        }
        
        print(f"Best weights found: {best_weights}")
        print(f"Best score: {best_trial.value:.4f}")
        
        return {
            'best_weights': best_weights,
            'best_score': best_trial.value,
            'final_metrics': final_metrics,
            'study': study,
            'best_trial': best_trial
        }
    
    def cross_validation_optimization(self, n_folds: int = 5) -> Dict[str, Any]:
        """
        Perform cross-validation for more robust weight optimization
        """
        from sklearn.model_selection import StratifiedKFold
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(self.bert_preds, self.y_true)):
            print(f"Optimizing fold {fold + 1}/{n_folds}...")
            
            # Split data for this fold
            fold_train_bert = self.bert_preds[train_idx]
            fold_train_detectgpt = self.detectgpt_preds[train_idx]
            fold_train_y = self.y_true[train_idx]
            
            fold_val_bert = self.bert_preds[val_idx]
            fold_val_detectgpt = self.detectgpt_preds[val_idx]
            fold_val_y = self.y_true[val_idx]
            
            # Optimize weights for this fold
            fold_optimizer = HybridOptimizer(
                np.column_stack([fold_train_bert, 1-fold_train_bert]),  # Convert to 2D
                fold_train_detectgpt,
                fold_train_y
            )
            
            # Use grid search for each fold (faster than Optuna)
            fold_result = fold_optimizer.grid_search_weights()
            fold_results.append(fold_result)
        
        # Aggregate results across folds
        avg_bert_weight = np.mean([r['best_weights']['bert_weight'] for r in fold_results])
        avg_detectgpt_weight = np.mean([r['best_weights']['detectgpt_weight'] for r in fold_results])
        
        # Normalize
        total = avg_bert_weight + avg_detectgpt_weight
        final_weights = {
            'bert_weight': avg_bert_weight / total,
            'detectgpt_weight': avg_detectgpt_weight / total
        }
        
        # Calculate final metrics
        hybrid_preds = final_weights['bert_weight'] * self.val_bert + final_weights['detectgpt_weight'] * self.val_detectgpt
        hybrid_binary = (hybrid_preds > 0.5).astype(int)
        
        final_metrics = {
            'accuracy': accuracy_score(self.val_y, hybrid_binary),
            'f1': f1_score(self.val_y, hybrid_binary, average='weighted'),
            'roc_auc': roc_auc_score(self.val_y, hybrid_preds)
        }
        
        print(f"Cross-validated weights: {final_weights}")
        print(f"Cross-validated metrics: {final_metrics}")
        
        return {
            'final_weights': final_weights,
            'final_metrics': final_metrics,
            'fold_results': fold_results
        }
    
    def evaluate_weights(self, bert_weight: float, detectgpt_weight: float) -> Dict[str, float]:
        """
        Evaluate specific weight combination
        """
        # Normalize weights
        total = bert_weight + detectgpt_weight
        bert_w_norm = bert_weight / total
        detectgpt_w_norm = detectgpt_weight / total
        
        # Calculate hybrid predictions
        hybrid_preds = bert_w_norm * self.val_bert + detectgpt_w_norm * self.val_detectgpt
        
        # Convert to binary predictions
        hybrid_binary = (hybrid_preds > 0.5).astype(int)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(self.val_y, hybrid_binary),
            'f1': f1_score(self.val_y, hybrid_binary, average='weighted'),
            'roc_auc': roc_auc_score(self.val_y, hybrid_preds),
            'precision': precision_score(self.val_y, hybrid_binary, average='weighted'),
            'recall': recall_score(self.val_y, hybrid_binary, average='weighted')
        }
        
        return metrics

class AdaptiveHybridModel:
    """
    Adaptive hybrid model that can adjust weights based on text characteristics
    """
    
    def __init__(self, base_weights: Dict[str, float]):
        self.base_weights = base_weights
        
    def adaptive_weighting(self, text_features: np.ndarray, bert_preds: np.ndarray, 
                          detectgpt_preds: np.ndarray) -> np.ndarray:
        """
        Adjust weights based on text characteristics (length, complexity, etc.)
        """
        # Simple adaptive strategy: use more DetectGPT for longer texts
        text_lengths = text_features[:, 0]  # Assuming first feature is text length
        
        # Normalize lengths to [0,1]
        norm_lengths = (text_lengths - text_lengths.min()) / (text_lengths.max() - text_lengths.min() + 1e-8)
        
        # Adjust weights: longer texts get more DetectGPT weight
        bert_weights_adj = self.base_weights['bert_weight'] * (1 - 0.3 * norm_lengths)
        detectgpt_weights_adj = self.base_weights['detectgpt_weight'] * (1 + 0.3 * norm_lengths)
        
        # Normalize weights
        total = bert_weights_adj + detectgpt_weights_adj
        bert_weights_norm = bert_weights_adj / total
        detectgpt_weights_norm = detectgpt_weights_adj / total
        
        # Calculate adaptive hybrid predictions
        hybrid_preds = (bert_weights_norm * bert_preds + 
                       detectgpt_weights_norm * detectgpt_preds)
        
        return hybrid_preds

if __name__ == "__main__":
    # Example usage
    print("Hybrid Model Weight Optimizer")
    print("=" * 50)
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    
    # Sample predictions from BERT and DetectGPT
    bert_preds = np.random.random(n_samples)
    detectgpt_scores = np.random.random(n_samples)
    y_true = np.random.randint(0, 2, n_samples)
    
    # Create optimizer
    optimizer = HybridOptimizer(bert_preds, detectgpt_scores, y_true)
    
    # Grid search
    grid_results = optimizer.grid_search_weights()
    
    # Optuna optimization (commented out for speed in example)
    # optuna_results = optimizer.optuna_optimization(n_trials=50)
    
    print("Grid search completed!")
