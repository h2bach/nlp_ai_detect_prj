#!/usr/bin/env python3
"""
Long Sequence Handler with Chunking and Sliding Window
Addresses the >512 token truncation issue
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer
import warnings
warnings.filterwarnings('ignore')

class LongSequenceHandler:
    """
    Handle sequences longer than model's maximum length using various strategies
    """
    
    def __init__(self, tokenizer, max_length: int = 512, overlap_ratio: float = 0.25):
        """
        Initialize sequence handler
        
        Args:
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length for the model
            overlap_ratio: Overlap ratio for sliding window (0.25 = 25% overlap)
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.overlap_ratio = overlap_ratio
        self.stride = int(max_length * (1 - overlap_ratio))
        
    def chunk_text(self, text: str, strategy: str = "sliding") -> List[str]:
        """
        Split long text into chunks using different strategies
        
        Args:
            text: Input text to chunk
            strategy: "sliding", "simple", or "sentence"
        
        Returns:
            List of text chunks
        """
        if strategy == "sliding":
            return self._sliding_window_chunk(text)
        elif strategy == "simple":
            return self._simple_chunk(text)
        elif strategy == "sentence":
            return self._sentence_chunk(text)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def _sliding_window_chunk(self, text: str) -> List[str]:
        """Chunk text using sliding window with overlap"""
        # Tokenize the entire text
        tokens = self.tokenizer.tokenize(text)
        
        if len(tokens) <= self.max_length:
            return [text]
        
        chunks = []
        start_idx = 0
        
        while start_idx < len(tokens):
            end_idx = min(start_idx + self.max_length, len(tokens))
            chunk_tokens = tokens[start_idx:end_idx]
            
            # Convert tokens back to text
            chunk_text = self.tokenizer.convert_tokens_to_string(chunk_tokens)
            chunks.append(chunk_text)
            
            # Move to next chunk with stride
            start_idx += self.stride
            
            # Break if we've reached the end
            if end_idx >= len(tokens):
                break
        
        return chunks
    
    def _simple_chunk(self, text: str) -> List[str]:
        """Simple chunking without overlap"""
        tokens = self.tokenizer.tokenize(text)
        
        if len(tokens) <= self.max_length:
            return [text]
        
        chunks = []
        for i in range(0, len(tokens), self.max_length):
            chunk_tokens = tokens[i:i + self.max_length]
            chunk_text = self.tokenizer.convert_tokens_to_string(chunk_tokens)
            chunks.append(chunk_text)
        
        return chunks
    
    def _sentence_chunk(self, text: str) -> List[str]:
        """Chunk by sentence boundaries"""
        # Simple sentence splitting (can be improved with better sentence tokenizers)
        sentences = text.split('. ')
        
        chunks = []
        current_chunk = ""
        current_tokens = 0
        
        for sentence in sentences:
            # Add period back if it was removed
            if sentence != sentences[-1]:
                sentence += ". "
            
            # Check token count
            sentence_tokens = len(self.tokenizer.tokenize(sentence))
            
            if current_tokens + sentence_tokens <= self.max_length:
                current_chunk += sentence
                current_tokens += sentence_tokens
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
                current_tokens = sentence_tokens
        
        # Add the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def process_long_sequence(self, text: str, model, chunking_strategy: str = "sliding",
                           aggregation_method: str = "mean") -> Dict[str, torch.Tensor]:
        """
        Process long sequence by chunking and aggregating results
        
        Args:
            text: Input text
            model: PyTorch model for inference
            chunking_strategy: How to chunk the text
            aggregation_method: How to aggregate chunk results ("mean", "max", "attention")
        
        Returns:
            Dictionary with aggregated results
        """
        # Chunk the text
        chunks = self.chunk_text(text, strategy=chunking_strategy)
        
        if len(chunks) == 1:
            # Process normally if text is short enough
            return self._process_single_chunk(chunks[0], model)
        
        # Process each chunk
        chunk_results = []
        chunk_weights = []
        
        for i, chunk in enumerate(chunks):
            result = self._process_single_chunk(chunk, model)
            chunk_results.append(result)
            
            # Calculate weight based on chunk length and position
            weight = len(chunk) / len(text)
            if aggregation_method == "attention":
                # Give more weight to middle chunks
                position_weight = 1.0 - abs(i - len(chunks)/2) / (len(chunks)/2)
                weight *= position_weight
            chunk_weights.append(weight)
        
        # Normalize weights
        chunk_weights = np.array(chunk_weights)
        chunk_weights = chunk_weights / chunk_weights.sum()
        
        # Aggregate results
        aggregated = self._aggregate_chunk_results(chunk_results, chunk_weights, aggregation_method)
        
        return aggregated
    
    def _process_single_chunk(self, text: str, model) -> Dict[str, torch.Tensor]:
        """Process a single chunk through the model"""
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Move to device if model is on GPU
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        result = {
            'logits': outputs.logits,
            'hidden_states': outputs.hidden_states[-1] if hasattr(outputs, 'hidden_states') else None,
            'attention': outputs.attentions[-1] if hasattr(outputs, 'attentions') else None
        }
        
        return result
    
    def _aggregate_chunk_results(self, chunk_results: List[Dict[str, torch.Tensor]], 
                               weights: np.ndarray, method: str) -> Dict[str, torch.Tensor]:
        """Aggregate results from multiple chunks"""
        if method == "mean":
            # Weighted mean aggregation
            aggregated = {}
            
            # Aggregate logits
            logits = torch.stack([r['logits'] for r in chunk_results])
            weights_tensor = torch.tensor(weights, device=logits.device).unsqueeze(-1).unsqueeze(-1)
            aggregated['logits'] = (logits * weights_tensor).sum(dim=0)
            
            # Aggregate hidden states if available
            if chunk_results[0]['hidden_states'] is not None:
                hidden_states = torch.stack([r['hidden_states'] for r in chunk_results])
                weights_tensor = torch.tensor(weights, device=hidden_states.device).unsqueeze(-1).unsqueeze(-1)
                aggregated['hidden_states'] = (hidden_states * weights_tensor).sum(dim=0)
            
            return aggregated
            
        elif method == "max":
            # Max pooling aggregation
            aggregated = {}
            
            # Max logits
            logits = torch.stack([r['logits'] for r in chunk_results])
            aggregated['logits'] = logits.max(dim=0)[0]
            
            # Max hidden states if available
            if chunk_results[0]['hidden_states'] is not None:
                hidden_states = torch.stack([r['hidden_states'] for r in chunk_results])
                aggregated['hidden_states'] = hidden_states.max(dim=0)[0]
            
            return aggregated
            
        elif method == "attention":
            # Attention-based aggregation (simplified)
            aggregated = {}
            
            # Use logits as attention scores
            logits = torch.stack([r['logits'] for r in chunk_results])
            attention_scores = torch.softmax(logits.mean(dim=-1), dim=0)
            
            # Weighted aggregation
            aggregated['logits'] = (logits * attention_scores.unsqueeze(-1)).sum(dim=0)
            
            if chunk_results[0]['hidden_states'] is not None:
                hidden_states = torch.stack([r['hidden_states'] for r in chunk_results])
                aggregated['hidden_states'] = (hidden_states * attention_scores.unsqueeze(-1).unsqueeze(-1)).sum(dim=0)
            
            return aggregated
        
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
    
    def get_chunk_statistics(self, text: str) -> Dict[str, any]:
        """Get statistics about chunking"""
        strategies = ["sliding", "simple", "sentence"]
        stats = {}
        
        for strategy in strategies:
            chunks = self.chunk_text(text, strategy=strategy)
            chunk_lengths = [len(self.tokenizer.tokenize(chunk)) for chunk in chunks]
            
            stats[strategy] = {
                'num_chunks': len(chunks),
                'chunk_lengths': chunk_lengths,
                'min_chunk_length': min(chunk_lengths),
                'max_chunk_length': max(chunk_lengths),
                'avg_chunk_length': np.mean(chunk_lengths),
                'total_tokens': sum(chunk_lengths)
            }
        
        return stats

class HierarchicalProcessor:
    """
    Hierarchical processing for very long documents
    Uses chunk-level and document-level representations
    """
    
    def __init__(self, tokenizer, chunk_handler: LongSequenceHandler):
        self.tokenizer = tokenizer
        self.chunk_handler = chunk_handler
    
    def process_document(self, text: str, chunk_encoder, document_aggregator) -> Dict[str, torch.Tensor]:
        """
        Process document using hierarchical approach
        
        Args:
            text: Input document
            chunk_encoder: Model that encodes individual chunks
            document_aggregator: Model that aggregates chunk representations
        
        Returns:
            Document-level representation
        """
        # Get chunks
        chunks = self.chunk_handler.chunk_text(text, strategy="sliding")
        
        if len(chunks) == 1:
            # Single chunk - process normally
            return chunk_encoder(chunks[0])
        
        # Encode each chunk
        chunk_representations = []
        for chunk in chunks:
            chunk_repr = chunk_encoder(chunk)
            chunk_representations.append(chunk_repr)
        
        # Aggregate to document level
        doc_representation = document_aggregator(chunk_representations)
        
        return doc_representation

def create_sequence_handler(model_name: str = "vinai/phobert-base", 
                          max_length: int = 512) -> LongSequenceHandler:
    """Factory function to create sequence handler"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return LongSequenceHandler(tokenizer, max_length)

if __name__ == "__main__":
    # Example usage
    print("Long Sequence Handler")
    print("=" * 50)
    
    # Create tokenizer
    tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
    
    # Create handler
    handler = LongSequenceHandler(tokenizer, max_length=512, overlap_ratio=0.25)
    
    # Test with long text
    long_text = "Đây là một đoạn văn bản rất dài để kiểm tra hệ thống xử lý chuỗi dài. " * 100
    
    # Get chunk statistics
    stats = handler.get_chunk_statistics(long_text)
    
    for strategy, stat in stats.items():
        print(f"\n{strategy.title()} strategy:")
        print(f"  Number of chunks: {stat['num_chunks']}")
        print(f"  Average chunk length: {stat['avg_chunk_length']:.1f}")
        print(f"  Total tokens: {stat['total_tokens']}")
    
    print("\nSequence handler ready!")
