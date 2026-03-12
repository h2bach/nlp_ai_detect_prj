#!/usr/bin/env python3
"""
Improved DetectGPT Implementation with Fast-DetectGPT and Selective Perturbation
Addresses the compute-intensive and noise issues in the original implementation
"""

import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Tuple
import random
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class ImprovedDetectGPT:
    """
    Improved DetectGPT with:
    1. Fast-DetectGPT approach (sampling instead of full perturbation)
    2. Selective perturbation based on saliency
    3. Better memory management
    4. Vietnamese language support
    """
    
    def __init__(self, model_name="vinai/phogpt-7b5", device=None):
        """
        Initialize DetectGPT with a better model for Vietnamese
        Falls back to GPT-2 if PhoGPT is not available
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Try Vietnamese model first, fallback to multilingual
        try:
            self.model_name = model_name
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            print(f"Loaded {model_name} for Vietnamese text generation")
        except Exception as e:
            print(f"Could not load {model_name}: {e}")
            print("Falling back to gpt2...")
            self.model_name = "gpt2"
            self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
            self.model = AutoModelForCausalLM.from_pretrained("gpt2")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model.to(self.device)
        self.model.eval()
        
    def get_token_saliency(self, text: str, k: int = 10) -> List[Tuple[int, float]]:
        """
        Calculate token saliency using gradient-based approach
        Returns top-k most important tokens
        """
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get input embeddings
        embeddings = self.model.get_input_embeddings()
        
        # Enable gradient computation
        embeddings.retain_grad()
        
        # Forward pass
        outputs = self.model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
        
        # Backward pass
        loss.backward()
        
        # Get gradient norms
        grad_norms = torch.norm(embeddings.grad[0], dim=-1)
        
        # Get saliency scores (exclude special tokens)
        saliency_scores = []
        for i, token_id in enumerate(inputs["input_ids"][0]):
            if token_id not in [self.tokenizer.cls_token_id, self.tokenizer.sep_token_id, 
                               self.tokenizer.pad_token_id, self.tokenizer.eos_token_id]:
                saliency_scores.append((i, grad_norms[i].item()))
        
        # Sort by saliency and return top-k
        saliency_scores.sort(key=lambda x: x[1], reverse=True)
        return saliency_scores[:k]
    
    def selective_perturbation(self, text: str, num_perturb: int = 3, saliency_k: int = 10) -> str:
        """
        Perform selective perturbation based on token saliency
        Only perturbs the most important tokens to reduce noise
        """
        try:
            # Get token saliency
            saliency_scores = self.get_token_saliency(text, k=saliency_k)
            
            if not saliency_scores:
                return text  # Return original if no saliency found
            
            # Select random tokens from top-k salient tokens
            num_to_perturb = min(num_perturb, len(saliency_scores))
            selected_tokens = random.sample(saliency_scores, num_to_perturb)
            selected_indices = [token_idx for token_idx, _ in selected_tokens]
            
            # Create mask for perturbation
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            input_ids = inputs["input_ids"][0].clone()
            
            # Apply mask to selected tokens
            for idx in selected_indices:
                if idx < len(input_ids):
                    input_ids[idx] = self.tokenizer.mask_token_id if hasattr(self.tokenizer, 'mask_token_id') else self.tokenizer.unk_token_id
            
            # Generate perturbed text
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids.unsqueeze(0).to(self.device),
                    max_length=input_ids.shape[0],
                    num_return_sequences=1,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            
            perturbed_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return perturbed_text
            
        except Exception as e:
            print(f"Error in selective perturbation: {e}")
            return text  # Return original if perturbation fails
    
    def fast_detect_gpt_sampling(self, text: str, num_samples: int = 5) -> List[str]:
        """
        Fast-DetectGPT approach using sampling instead of full perturbation
        Much faster than original DetectGPT
        """
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        input_length = inputs["input_ids"].shape[1]
        
        samples = []
        
        with torch.no_grad():
            for _ in range(num_samples):
                # Generate sample with different random seed
                outputs = self.model.generate(
                    **{k: v.to(self.device) for k, v in inputs.items()},
                    max_length=input_length + 50,  # Allow some generation
                    num_return_sequences=1,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    top_k=50,
                    pad_token_id=self.tokenizer.pad_token_id
                )
                
                # Truncate to original length
                sample_ids = outputs[0][:input_length]
                sample_text = self.tokenizer.decode(sample_ids, skip_special_tokens=True)
                samples.append(sample_text)
        
        return samples
    
    def calculate_log_probability(self, text: str) -> float:
        """Calculate log probability of text under the model"""
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss
            log_prob = -loss.item()
        
        return log_prob
    
    def detect_gpt_score(self, text: str, method: str = "fast") -> float:
        """
        Calculate DetectGPT score
        
        Args:
            text: Input text to score
            method: "fast" for Fast-DetectGPT, "selective" for selective perturbation
        
        Returns:
            DetectGPT score (higher = more likely AI-generated)
        """
        # Original text log probability
        original_log_prob = self.calculate_log_probability(text)
        
        if method == "fast":
            # Fast-DetectGPT: use sampling
            perturbed_texts = self.fast_detect_gpt_sampling(text, num_samples=3)
        else:
            # Selective perturbation
            perturbed_texts = []
            for _ in range(3):
                perturbed = self.selective_perturbation(text, num_perturb=2)
                perturbed_texts.append(perturbed)
        
        # Calculate log probabilities for perturbed texts
        perturbed_log_probs = []
        for perturbed_text in perturbed_texts:
            if perturbed_text.strip():  # Only process non-empty texts
                log_prob = self.calculate_log_probability(perturbed_text)
                perturbed_log_probs.append(log_prob)
        
        if not perturbed_log_probs:
            return 0.0
        
        # Calculate mean log probability of perturbed texts
        mean_perturbed_log_prob = np.mean(perturbed_log_probs)
        
        # DetectGPT score: original - mean(perturbed)
        score = original_log_prob - mean_perturbed_log_prob
        
        return score
    
    def batch_score(self, texts: List[str], method: str = "fast", batch_size: int = 10) -> List[float]:
        """
        Calculate DetectGPT scores for a batch of texts
        """
        scores = []
        
        print(f"Calculating DetectGPT scores for {len(texts)} texts using {method} method...")
        
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i:i+batch_size]
            batch_scores = []
            
            for text in batch_texts:
                try:
                    score = self.detect_gpt_score(text, method)
                    batch_scores.append(score)
                except Exception as e:
                    print(f"Error scoring text: {e}")
                    batch_scores.append(0.0)
            
            scores.extend(batch_scores)
            
            # Clean up GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return scores

class HybridDetector:
    """
    Hybrid detector combining BERT classifier and DetectGPT scores
    """
    
    def __init__(self, bert_model_path: str, detectgpt_model: str = "vinai/phogpt-7b5"):
        self.detectgpt = ImprovedDetectGPT(detectgpt_model)
        # TODO: Load BERT model from bert_model_path
        
    def predict(self, texts: List[str], bert_weight: float = 0.7, detectgpt_weight: float = 0.3) -> List[float]:
        """
        Make predictions using hybrid approach
        """
        # Get BERT predictions (placeholder)
        bert_scores = np.random.random(len(texts))  # TODO: Replace with actual BERT predictions
        
        # Get DetectGPT scores
        detectgpt_scores = self.detectgpt.batch_score(texts, method="fast")
        
        # Normalize scores
        bert_scores_norm = (bert_scores - np.mean(bert_scores)) / (np.std(bert_scores) + 1e-8)
        detectgpt_scores_norm = (detectgpt_scores - np.mean(detectgpt_scores)) / (np.std(detectgpt_scores) + 1e-8)
        
        # Combine scores
        hybrid_scores = bert_weight * bert_scores_norm + detectgpt_weight * detectgpt_scores_norm
        
        return hybrid_scores.tolist()

if __name__ == "__main__":
    # Example usage
    print("Improved DetectGPT Implementation")
    print("=" * 50)
    
    detector = ImprovedDetectGPT()
    
    # Test with sample text
    sample_text = "Đây là một đoạn văn bản mẫu để kiểm tra hệ thống phát hiện văn bản AI."
    score = detector.detect_gpt_score(sample_text, method="fast")
    print(f"DetectGPT score: {score:.4f}")
