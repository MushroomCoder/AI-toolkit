"""
Dynamic Text Chunking System

Intelligent text segmentation that preserves semantic meaning while optimizing for context windows.
"""

import re
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
import numpy as np
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from loguru import logger

@dataclass
class Chunk:
    """A text chunk with metadata."""
    text: str
    start_index: int
    end_index: int
    semantic_score: float
    token_count: int
    chunk_type: str  # 'paragraph', 'sentence', 'section', etc.
    metadata: Dict[str, Any]

class DynamicChunker(BaseModel):
    """Intelligent text chunking system."""
    
    name: str = "DynamicChunker"
    model_name: str = "all-MiniLM-L6-v2"
    max_chunk_size: int = 512
    min_chunk_size: int = 50
    overlap_size: int = 50
    semantic_threshold: float = 0.7
    embedding_model: Optional[SentenceTransformer] = None
    chunking_history: List[Any] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(self.model_name)
    
    def chunk_text(self, text: str, strategy: str = "semantic") -> List[Chunk]:
        """
        Chunk text using specified strategy.
        
        Args:
            text: Text to chunk
            strategy: Chunking strategy ('semantic', 'fixed', 'paragraph', 'sentence')
            
        Returns:
            List of Chunk objects
        """
        if strategy == "semantic":
            return self._semantic_chunking(text)
        elif strategy == "fixed":
            return self._fixed_chunking(text)
        elif strategy == "paragraph":
            return self._paragraph_chunking(text)
        elif strategy == "sentence":
            return self._sentence_chunking(text)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
    
    def _semantic_chunking(self, text: str) -> List[Chunk]:
        """Semantic chunking that preserves meaning boundaries."""
        # Split into sentences first
        sentences = self._split_sentences(text)
        
        chunks = []
        current_chunk = []
        current_start = 0
        current_tokens = 0
        
        for i, sentence in enumerate(sentences):
            sentence_tokens = len(sentence.split())
            
            # Check if adding this sentence would exceed max size
            if current_tokens + sentence_tokens > self.max_chunk_size and current_chunk:
                # Create chunk from current sentences
                chunk_text = " ".join(current_chunk)
                chunk = self._create_chunk(chunk_text, current_start, i, "semantic")
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap_sentences = current_chunk[-2:] if len(current_chunk) >= 2 else current_chunk
                current_chunk = overlap_sentences
                current_start = i - len(overlap_sentences)
                current_tokens = sum(len(s.split()) for s in overlap_sentences)
            
            # Add sentence to current chunk
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
            
            # Check semantic coherence
            if len(current_chunk) > 1:
                coherence = self._calculate_semantic_coherence(current_chunk)
                if coherence < self.semantic_threshold and len(current_chunk) > 2:
                    # Create chunk before this sentence
                    chunk_text = " ".join(current_chunk[:-1])
                    chunk = self._create_chunk(chunk_text, current_start, i-1, "semantic")
                    chunks.append(chunk)
                    
                    # Start new chunk
                    current_chunk = [current_chunk[-1]]
                    current_start = i
                    current_tokens = sentence_tokens
        
        # Add final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunk = self._create_chunk(chunk_text, current_start, len(sentences), "semantic")
            chunks.append(chunk)
        
        return chunks
    
    def _fixed_chunking(self, text: str) -> List[Chunk]:
        """Fixed-size chunking with overlap."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + self.max_chunk_size, len(text))
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence boundary near the end
                for i in range(end, max(start + self.min_chunk_size, end - 100), -1):
                    if text[i] in '.!?':
                        end = i + 1
                        break
            
            chunk_text = text[start:end]
            chunk = self._create_chunk(chunk_text, start, end, "fixed")
            chunks.append(chunk)
            
            # Move start position with overlap
            start = max(start + 1, end - self.overlap_size)
        
        return chunks
    
    def _paragraph_chunking(self, text: str) -> List[Chunk]:
        """Chunk by paragraphs."""
        paragraphs = text.split('\n\n')
        chunks = []
        current_pos = 0
        
        for i, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                current_pos += len(paragraph) + 2  # +2 for '\n\n'
                continue
            
            # Check if paragraph is too long
            if len(paragraph.split()) > self.max_chunk_size:
                # Split long paragraph
                sub_chunks = self._semantic_chunking(paragraph)
                for sub_chunk in sub_chunks:
                    sub_chunk.start_index += current_pos
                    sub_chunk.end_index += current_pos
                    chunks.append(sub_chunk)
            else:
                chunk = self._create_chunk(paragraph, current_pos, current_pos + len(paragraph), "paragraph")
                chunks.append(chunk)
            
            current_pos += len(paragraph) + 2
        
        return chunks
    
    def _sentence_chunking(self, text: str) -> List[Chunk]:
        """Chunk by sentences."""
        sentences = self._split_sentences(text)
        chunks = []
        current_pos = 0
        
        for i, sentence in enumerate(sentences):
            chunk = self._create_chunk(sentence, current_pos, current_pos + len(sentence), "sentence")
            chunks.append(chunk)
            current_pos += len(sentence) + 1  # +1 for space
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # More sophisticated sentence splitting
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(sentence_pattern, text)
        
        # Clean up sentences
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    def _calculate_semantic_coherence(self, sentences: List[str]) -> float:
        """Calculate semantic coherence between sentences."""
        if len(sentences) < 2:
            return 1.0
        
        # Get embeddings for all sentences
        embeddings = self.embedding_model.encode(sentences)
        
        # Calculate pairwise similarities
        similarities = []
        for i in range(len(embeddings) - 1):
            similarity = np.dot(embeddings[i], embeddings[i + 1])
            similarities.append(similarity)
        
        return np.mean(similarities)
    
    def _create_chunk(self, text: str, start_index: int, end_index: int, chunk_type: str) -> Chunk:
        """Create a Chunk object with metadata."""
        # Calculate semantic score
        semantic_score = self._calculate_semantic_score(text)
        
        # Count tokens (simplified)
        token_count = len(text.split())
        
        metadata = {
            "chunk_type": chunk_type,
            "created_at": datetime.now().isoformat(),
            "text_length": len(text),
            "word_count": len(text.split()),
            "sentence_count": len(self._split_sentences(text))
        }
        
        return Chunk(
            text=text,
            start_index=start_index,
            end_index=end_index,
            semantic_score=semantic_score,
            token_count=token_count,
            chunk_type=chunk_type,
            metadata=metadata
        )
    
    def _calculate_semantic_score(self, text: str) -> float:
        """Calculate semantic coherence score for a chunk."""
        sentences = self._split_sentences(text)
        
        if len(sentences) < 2:
            return 1.0
        
        return self._calculate_semantic_coherence(sentences)
    
    def optimize_chunks(self, chunks: List[Chunk], target_size: int) -> List[Chunk]:
        """Optimize chunks to meet target size requirements."""
        optimized_chunks = []
        
        for chunk in chunks:
            if chunk.token_count <= target_size:
                optimized_chunks.append(chunk)
            else:
                # Split oversized chunk
                sub_chunks = self._split_large_chunk(chunk, target_size)
                optimized_chunks.extend(sub_chunks)
        
        return optimized_chunks
    
    def _split_large_chunk(self, chunk: Chunk, target_size: int) -> List[Chunk]:
        """Split a large chunk into smaller chunks."""
        sentences = self._split_sentences(chunk.text)
        sub_chunks = []
        current_chunk = []
        current_tokens = 0
        current_start = chunk.start_index
        
        for i, sentence in enumerate(sentences):
            sentence_tokens = len(sentence.split())
            
            if current_tokens + sentence_tokens > target_size and current_chunk:
                # Create sub-chunk
                sub_text = " ".join(current_chunk)
                sub_chunk = self._create_chunk(sub_text, current_start, 
                                             current_start + len(sub_text), "sub")
                sub_chunks.append(sub_chunk)
                
                # Start new sub-chunk
                current_chunk = [sentence]
                current_tokens = sentence_tokens
                current_start = chunk.start_index + len(" ".join(current_chunk[:-1])) + 1
            else:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens
        
        # Add final sub-chunk
        if current_chunk:
            sub_text = " ".join(current_chunk)
            sub_chunk = self._create_chunk(sub_text, current_start, 
                                         current_start + len(sub_text), "sub")
            sub_chunks.append(sub_chunk)
        
        return sub_chunks
    
    def merge_small_chunks(self, chunks: List[Chunk], min_size: int) -> List[Chunk]:
        """Merge small chunks to meet minimum size requirements."""
        if not chunks:
            return chunks
        
        merged_chunks = []
        current_chunk = chunks[0]
        
        for next_chunk in chunks[1:]:
            if (current_chunk.token_count + next_chunk.token_count <= self.max_chunk_size and
                current_chunk.token_count < min_size):
                # Merge chunks
                merged_text = current_chunk.text + " " + next_chunk.text
                merged_chunk = self._create_chunk(
                    merged_text, 
                    current_chunk.start_index, 
                    next_chunk.end_index, 
                    "merged"
                )
                current_chunk = merged_chunk
            else:
                merged_chunks.append(current_chunk)
                current_chunk = next_chunk
        
        merged_chunks.append(current_chunk)
        return merged_chunks
    
    def get_chunking_stats(self) -> Dict[str, Any]:
        """Get statistics about chunking performance."""
        if not self.chunking_history:
            return {"total_chunks": 0}
        
        total_chunks = len(self.chunking_history)
        avg_chunk_size = np.mean([chunk.token_count for chunk in self.chunking_history])
        avg_semantic_score = np.mean([chunk.semantic_score for chunk in self.chunking_history])
        
        return {
            "total_chunks": total_chunks,
            "average_chunk_size": avg_chunk_size,
            "average_semantic_score": avg_semantic_score,
            "chunk_types": self._get_chunk_type_distribution()
        }
    
    def _get_chunk_type_distribution(self) -> Dict[str, int]:
        """Get distribution of chunk types."""
        type_counts = {}
        for chunk in self.chunking_history:
            chunk_type = chunk.chunk_type
            type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
        return type_counts 