#!/usr/bin/env python3
"""
Enhanced Evaluation Utilities with ROC-AUC, PR-Curves, and Comprehensive Metrics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    roc_curve, auc, precision_recall_curve, classification_report
)
from sklearn.model_selection import learning_curve
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from typing import Dict, List, Tuple, Any

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class EnhancedEvaluator:
    """
    Comprehensive evaluation with advanced metrics and visualizations
    """
    
    def __init__(self):
        self.results = {}
        
    def calculate_comprehensive_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics
        """
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        # Add ROC-AUC if probabilities are provided
        if y_prob is not None:
            try:
                roc_auc = roc_auc_score(y_true, y_prob)
                metrics['roc_auc'] = roc_auc
            except ValueError as e:
                print(f"Could not calculate ROC-AUC: {e}")
                metrics['roc_auc'] = 0.0
        
        # Add PR-AUC if probabilities are provided
        if y_prob is not None:
            try:
                precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
                pr_auc = auc(recall_curve, precision_curve)
                metrics['pr_auc'] = pr_auc
            except ValueError as e:
                print(f"Could not calculate PR-AUC: {e}")
                metrics['pr_auc'] = 0.0
        
        return metrics
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, labels: List[str] = ['Human', 'AI'], title: str = "Confusion Matrix"):
        """
        Plot enhanced confusion matrix
        """
        cm = confusion_matrix(y_true, y_pred)
        
        # Calculate percentages
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Raw counts
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax1)
        ax1.set_title(f'{title} - Raw Counts')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')
        
        # Percentages
        sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax2)
        ax2.set_title(f'{title} - Percentages')
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('Actual')
        
        plt.tight_layout()
        return fig
    
    def plot_roc_curve(self, y_true: np.ndarray, y_prob: np.ndarray, model_name: str = "Model"):
        """
        Plot ROC curve with AUC
        """
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        fig = go.Figure()
        
        # ROC curve
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'{model_name} (AUC = {roc_auc:.3f})',
            line=dict(color='blue', width=2)
        ))
        
        # Diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'ROC Curve - {model_name}',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=700,
            height=500,
            showlegend=True
        )
        
        return fig
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_prob: np.ndarray, model_name: str = "Model"):
        """
        Plot Precision-Recall curve
        """
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(recall, precision)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=recall, y=precision,
            mode='lines',
            name=f'{model_name} (AUC = {pr_auc:.3f})',
            line=dict(color='green', width=2)
        ))
        
        # Baseline (random classifier)
        baseline_precision = np.sum(y_true) / len(y_true)
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[baseline_precision, baseline_precision],
            mode='lines',
            name=f'Random Classifier ({baseline_precision:.3f})',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'Precision-Recall Curve - {model_name}',
            xaxis_title='Recall',
            yaxis_title='Precision',
            width=700,
            height=500,
            showlegend=True
        )
        
        return fig
    
    def plot_learning_curve(self, estimator, X, y, cv=5, train_sizes=None):
        """
        Plot learning curve to detect overfitting
        """
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)
        
        train_sizes, train_scores, val_scores = learning_curve(
            estimator, X, y, cv=cv, train_sizes=train_sizes, n_jobs=-1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        fig = go.Figure()
        
        # Training scores
        fig.add_trace(go.Scatter(
            x=train_sizes,
            y=train_mean,
            mode='lines+markers',
            name='Training Score',
            line=dict(color='blue'),
            error_y=dict(type='data', array=train_std, visible=True)
        ))
        
        # Validation scores
        fig.add_trace(go.Scatter(
            x=train_sizes,
            y=val_mean,
            mode='lines+markers',
            name='Validation Score',
            line=dict(color='red'),
            error_y=dict(type='data', array=val_std, visible=True)
        ))
        
        fig.update_layout(
            title='Learning Curve',
            xaxis_title='Training Set Size',
            yaxis_title='Score',
            width=800,
            height=500,
            showlegend=True
        )
        
        return fig
    
    def compare_models(self, results_dict: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """
        Compare multiple models side by side
        """
        df = pd.DataFrame(results_dict).T
        
        # Create comparison plot
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        available_metrics = [m for m in metrics if m in df.columns]
        
        if available_metrics:
            fig = go.Figure()
            
            for metric in available_metrics:
                fig.add_trace(go.Bar(
                    name=metric.title(),
                    x=df.index,
                    y=df[metric],
                    text=df[metric].round(3),
                    textposition='auto'
                ))
            
            fig.update_layout(
                title='Model Comparison',
                xaxis_title='Models',
                yaxis_title='Score',
                barmode='group',
                width=800,
                height=500
            )
            
            return df, fig
        
        return df, None
    
    def detailed_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, 
                                     labels: List[str] = ['Human', 'AI'], model_name: str = "Model") -> Dict[str, Any]:
        """
        Generate detailed classification report
        """
        # Basic metrics
        metrics = self.calculate_comprehensive_metrics(y_true, y_pred, y_prob)
        
        # Classification report
        class_report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # ROC curve data
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_data = {'fpr': fpr, 'tpr': tpr}
        else:
            roc_data = None
        
        # PR curve data
        if y_prob is not None:
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_data = {'precision': precision, 'recall': recall}
        else:
            pr_data = None
        
        report = {
            'model_name': model_name,
            'metrics': metrics,
            'classification_report': class_report,
            'confusion_matrix': cm,
            'roc_curve': roc_data,
            'pr_curve': pr_data
        }
        
        return report
    
    def save_results(self, report: Dict[str, Any], filepath: str):
        """
        Save evaluation results to file
        """
        import json
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            return obj
        
        # Deep convert
        def deep_convert(obj):
            if isinstance(obj, dict):
                return {k: deep_convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [deep_convert(item) for item in obj]
            else:
                return convert_numpy(obj)
        
        converted_report = deep_convert(report)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(converted_report, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {filepath}")

def create_comprehensive_dashboard(reports: List[Dict[str, Any]], save_path: str = "dashboard.html"):
    """
    Create a comprehensive dashboard comparing multiple models
    """
    from plotly.subplots import make_subplots
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('ROC Curves', 'Precision-Recall Curves', 'Model Comparison', 'Confusion Matrices'),
        specs=[[{"type": "scatter"}, {"type": "scatter"}],
               [{"type": "bar"}, {"type": "heatmap"}]]
    )
    
    # Colors for different models
    colors = px.colors.qualitative.Set1
    
    for i, report in enumerate(reports):
        model_name = report['model_name']
        color = colors[i % len(colors)]
        
        # ROC curve
        if report['roc_curve']:
            fig.add_trace(
                go.Scatter(
                    x=report['roc_curve']['fpr'],
                    y=report['roc_curve']['tpr'],
                    mode='lines',
                    name=f'{model_name} ROC',
                    line=dict(color=color)
                ),
                row=1, col=1
            )
        
        # PR curve
        if report['pr_curve']:
            fig.add_trace(
                go.Scatter(
                    x=report['pr_curve']['recall'],
                    y=report['pr_curve']['precision'],
                    mode='lines',
                    name=f'{model_name} PR',
                    line=dict(color=color)
                ),
                row=1, col=2
            )
    
    # Add diagonal line for ROC
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(dash='dash')),
        row=1, col=1
    )
    
    # Model comparison bar chart
    models = [r['model_name'] for r in reports]
    metrics_data = {}
    
    for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
        metrics_data[metric] = [r['metrics'].get(metric, 0) for r in reports]
    
    for metric, values in metrics_data.items():
        fig.add_trace(
            go.Bar(x=models, y=values, name=metric.title()),
            row=2, col=1
        )
    
    fig.update_layout(
        title='Model Comparison Dashboard',
        height=800,
        showlegend=True
    )
    
    # Save as HTML
    fig.write_html(save_path)
    print(f"Dashboard saved to {save_path}")
    
    return fig

if __name__ == "__main__":
    # Example usage
    print("Enhanced Evaluation Utilities")
    print("=" * 50)
    
    evaluator = EnhancedEvaluator()
    
    # Generate sample data
    np.random.seed(42)
    y_true = np.random.randint(0, 2, 100)
    y_pred = np.random.randint(0, 2, 100)
    y_prob = np.random.random(100)
    
    # Calculate metrics
    metrics = evaluator.calculate_comprehensive_metrics(y_true, y_pred, y_prob)
    print("Metrics:", metrics)
