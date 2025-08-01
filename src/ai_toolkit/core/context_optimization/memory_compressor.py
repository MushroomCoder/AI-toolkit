"""
Memory Compression System

Efficient knowledge representation and compression for context windows.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
import numpy as np
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from loguru import logger

@dataclass
class CompressedMemory:
    """Compressed memory representation."""
    original_size: int
    compressed_size: int
    compression_ratio: float
    semantic_score: float
    key_concepts: List[str]
    compressed_content: str
    metadata: Dict[str, Any]

class MemoryCompressor(BaseModel):
    """Memory compression system for efficient knowledge representation."""
    
    name: str = "MemoryCompressor"
    model_name: str = "all-MiniLM-L6-v2"
    compression_threshold: float = 0.3
    max_key_concepts: int = 10
    embedding_model: Optional[SentenceTransformer] = None
    compression_history: List[Any] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(self.model_name)
    
    def compress_memory(self, content: str, target_size: Optional[int] = None) -> CompressedMemory:
        """Compress memory while preserving key information."""
        original_size = len(content.split())
        
        # Extract key concepts
        key_concepts = self._extract_key_concepts(content)
        
        # Generate compressed content
        compressed_content = self._generate_compressed_content(content, key_concepts, target_size)
        
        # Calculate compression metrics
        compressed_size = len(compressed_content.split())
        compression_ratio = 1 - (compressed_size / original_size)
        semantic_score = self._calculate_semantic_similarity(content, compressed_content)
        
        compressed_memory = CompressedMemory(
            original_size=original_size,
            compressed_size=compressed_size,
            compression_ratio=compression_ratio,
            semantic_score=semantic_score,
            key_concepts=key_concepts,
            compressed_content=compressed_content,
            metadata={
                "compression_method": "semantic",
                "timestamp": datetime.now().isoformat()
            }
        )
        
        self.compression_history.append(compressed_memory)
        return compressed_memory
    
    def _extract_key_concepts(self, content: str) -> List[str]:
        """Extract key concepts from content."""
        # Simple concept extraction (in production, use more sophisticated NLP)
        import re
        
        # Extract named entities and important terms
        concepts = []
        
        # Named entities (proper nouns)
        named_entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', content)
        concepts.extend(named_entities[:5])
        
        # Important terms (frequent words)
        words = content.lower().split()
        word_freq = {}
        for word in words:
            if len(word) > 3:  # Skip short words
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Get most frequent words
        frequent_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:5]
        concepts.extend([word for word, freq in frequent_words])
        
        return list(set(concepts))[:self.max_key_concepts]
    
    def _generate_compressed_content(self, content: str, key_concepts: List[str], 
                                   target_size: Optional[int] = None) -> str:
        """Generate compressed content preserving key concepts."""
        sentences = content.split('.')
        
        # Score sentences based on key concept presence
        sentence_scores = []
        for sentence in sentences:
            score = 0
            for concept in key_concepts:
                if concept.lower() in sentence.lower():
                    score += 1
            sentence_scores.append((sentence, score))
        
        # Sort sentences by score
        sorted_sentences = sorted(sentence_scores, key=lambda x: x[1], reverse=True)
        
        # Select top sentences
        if target_size:
            selected_sentences = []
            current_size = 0
            for sentence, score in sorted_sentences:
                sentence_size = len(sentence.split())
                if current_size + sentence_size <= target_size:
                    selected_sentences.append(sentence)
                    current_size += sentence_size
                else:
                    break
        else:
            # Select sentences with highest scores
            selected_sentences = [s for s, score in sorted_sentences if score > 0]
            selected_sentences = selected_sentences[:len(selected_sentences)//2]  # 50% compression
        
        return '. '.join(selected_sentences) + '.'
    
    def _calculate_semantic_similarity(self, original: str, compressed: str) -> float:
        """Calculate semantic similarity between original and compressed content."""
        if not original or not compressed:
            return 0.0
        
        # Generate embeddings
        original_embedding = self.embedding_model.encode([original])[0]
        compressed_embedding = self.embedding_model.encode([compressed])[0]
        
        # Calculate cosine similarity
        similarity = np.dot(original_embedding, compressed_embedding)
        
        return float(similarity)
    
    def get_compression_stats(self) -> Dict[str, Any]:
        """Get statistics about compression performance."""
        if not self.compression_history:
            return {"total_compressions": 0}
        
        total_compressions = len(self.compression_history)
        avg_compression_ratio = sum(c.compression_ratio for c in self.compression_history) / total_compressions
        avg_semantic_score = sum(c.semantic_score for c in self.compression_history) / total_compressions
        
        return {
            "total_compressions": total_compressions,
            "average_compression_ratio": avg_compression_ratio,
            "average_semantic_score": avg_semantic_score
        } 