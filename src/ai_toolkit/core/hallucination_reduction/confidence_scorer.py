"""
Confidence Scoring System

Advanced uncertainty quantification and reliability metrics for AI responses.
"""

import numpy as np
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
from pydantic import BaseModel, Field
from transformers import pipeline
import torch
from loguru import logger

@dataclass
class ConfidenceScore:
    """Detailed confidence score breakdown."""
    overall_score: float
    factual_confidence: float
    logical_confidence: float
    source_confidence: float
    temporal_confidence: float
    uncertainty_factors: List[str]
    reliability_indicators: Dict[str, float]
    timestamp: datetime

class ConfidenceScorer(BaseModel):
    """Advanced confidence scoring system for AI responses."""
    
    name: str = "ConfidenceScorer"
    model_name: str = "microsoft/DialoGPT-medium"
    min_confidence_threshold: float = 0.6
    high_confidence_threshold: float = 0.8
    classifier: Optional[Any] = None
    confidence_history: List[Any] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.classifier is None:
            self.classifier = self._initialize_classifier()
    
    def _initialize_classifier(self):
        """Initialize the confidence classification model."""
        try:
            # Use a pre-trained model for confidence scoring
            return pipeline(
                "text-classification",
                model="microsoft/DialoGPT-medium",
                return_all_scores=True
            )
        except Exception as e:
            logger.warning(f"Failed to initialize classifier: {e}")
            return None
    
    async def score_response(self, response: str, context: Optional[str] = None,
                           sources: Optional[List[str]] = None) -> ConfidenceScore:
        """
        Score the confidence of an AI response.
        
        Args:
            response: The AI response to score
            context: Additional context for scoring
            sources: List of sources used in the response
            
        Returns:
            ConfidenceScore with detailed breakdown
        """
        # Calculate different confidence components
        factual_confidence = await self._calculate_factual_confidence(response, context)
        logical_confidence = await self._calculate_logical_confidence(response)
        source_confidence = await self._calculate_source_confidence(sources or [])
        temporal_confidence = await self._calculate_temporal_confidence(response)
        
        # Calculate overall confidence
        overall_score = self._calculate_overall_confidence(
            factual_confidence, logical_confidence, source_confidence, temporal_confidence
        )
        
        # Identify uncertainty factors
        uncertainty_factors = self._identify_uncertainty_factors(
            response, factual_confidence, logical_confidence, source_confidence
        )
        
        # Calculate reliability indicators
        reliability_indicators = self._calculate_reliability_indicators(
            response, overall_score, uncertainty_factors
        )
        
        score = ConfidenceScore(
            overall_score=overall_score,
            factual_confidence=factual_confidence,
            logical_confidence=logical_confidence,
            source_confidence=source_confidence,
            temporal_confidence=temporal_confidence,
            uncertainty_factors=uncertainty_factors,
            reliability_indicators=reliability_indicators,
            timestamp=datetime.now()
        )
        
        # Store in history
        self.confidence_history.append(score)
        
        return score
    
    async def _calculate_factual_confidence(self, response: str, context: Optional[str] = None) -> float:
        """Calculate confidence based on factual accuracy indicators."""
        confidence_indicators = []
        
        # Check for specific factual claims
        factual_claims = self._extract_factual_claims(response)
        
        for claim in factual_claims:
            # Score based on claim specificity
            specificity_score = self._calculate_specificity_score(claim)
            confidence_indicators.append(specificity_score)
        
        # Check for hedging language (reduces confidence)
        hedging_penalty = self._calculate_hedging_penalty(response)
        
        # Check for source citations
        citation_bonus = self._calculate_citation_bonus(response)
        
        # Calculate base factual confidence
        if confidence_indicators:
            base_confidence = np.mean(confidence_indicators)
        else:
            base_confidence = 0.5  # Default for non-factual responses
        
        # Apply adjustments
        factual_confidence = base_confidence - hedging_penalty + citation_bonus
        
        return max(0.0, min(1.0, factual_confidence))
    
    def _extract_factual_claims(self, response: str) -> List[str]:
        """Extract factual claims from the response."""
        import re
        
        # Simple pattern matching for factual statements
        factual_patterns = [
            r'\b\d{4}\b',  # Years
            r'\b\d+\.?\d*\b',  # Numbers
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',  # Proper nouns
            r'according to',
            r'research shows',
            r'studies indicate'
        ]
        
        claims = []
        for pattern in factual_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            claims.extend(matches)
        
        return list(set(claims))  # Remove duplicates
    
    def _calculate_specificity_score(self, claim: str) -> float:
        """Calculate specificity score for a factual claim."""
        # More specific claims get higher scores
        specificity_factors = {
            'numbers': 0.3,
            'dates': 0.4,
            'proper_nouns': 0.2,
            'citations': 0.3
        }
        
        score = 0.5  # Base score
        
        if any(char.isdigit() for char in claim):
            score += specificity_factors['numbers']
        
        if any(word[0].isupper() for word in claim.split()):
            score += specificity_factors['proper_nouns']
        
        return min(1.0, score)
    
    def _calculate_hedging_penalty(self, response: str) -> float:
        """Calculate penalty for hedging language."""
        hedging_phrases = [
            'might', 'could', 'possibly', 'perhaps', 'maybe',
            'it seems', 'appears to', 'likely', 'probably',
            'I think', 'I believe', 'in my opinion'
        ]
        
        penalty = 0.0
        response_lower = response.lower()
        
        for phrase in hedging_phrases:
            if phrase in response_lower:
                penalty += 0.1
        
        return min(0.3, penalty)  # Cap at 30% penalty
    
    def _calculate_citation_bonus(self, response: str) -> float:
        """Calculate bonus for source citations."""
        citation_patterns = [
            r'according to',
            r'as stated by',
            r'research shows',
            r'studies indicate',
            r'\[.*?\]',  # Bracketed citations
            r'\(.*?\)'   # Parenthetical citations
        ]
        
        bonus = 0.0
        for pattern in citation_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                bonus += 0.1
        
        return min(0.2, bonus)  # Cap at 20% bonus
    
    async def _calculate_logical_confidence(self, response: str) -> float:
        """Calculate confidence based on logical consistency."""
        # Check for logical contradictions
        contradictions = self._detect_logical_contradictions(response)
        
        # Check for coherent structure
        coherence_score = self._calculate_coherence_score(response)
        
        # Check for reasoning quality
        reasoning_score = self._calculate_reasoning_score(response)
        
        # Combine scores
        logical_confidence = (coherence_score + reasoning_score) / 2
        
        # Apply contradiction penalty
        if contradictions:
            logical_confidence *= (1 - len(contradictions) * 0.2)
        
        return max(0.0, min(1.0, logical_confidence))
    
    def _detect_logical_contradictions(self, response: str) -> List[str]:
        """Detect logical contradictions in the response."""
        contradictions = []
        
        # Simple contradiction detection
        contradiction_pairs = [
            ('always', 'never'),
            ('all', 'none'),
            ('every', 'no'),
            ('true', 'false'),
            ('correct', 'incorrect')
        ]
        
        response_lower = response.lower()
        
        for word1, word2 in contradiction_pairs:
            if word1 in response_lower and word2 in response_lower:
                contradictions.append(f"{word1} vs {word2}")
        
        return contradictions
    
    def _calculate_coherence_score(self, response: str) -> float:
        """Calculate coherence score based on text structure."""
        sentences = response.split('.')
        
        if len(sentences) < 2:
            return 0.8  # Single sentence responses
        
        # Check for logical connectors
        connectors = ['however', 'therefore', 'thus', 'consequently', 'as a result']
        connector_count = sum(1 for connector in connectors if connector in response.lower())
        
        # Normalize by sentence count
        coherence_score = min(1.0, connector_count / len(sentences))
        
        return coherence_score
    
    def _calculate_reasoning_score(self, response: str) -> float:
        """Calculate reasoning quality score."""
        reasoning_indicators = [
            'because', 'since', 'as', 'due to', 'for this reason',
            'therefore', 'thus', 'consequently', 'as a result'
        ]
        
        indicator_count = sum(1 for indicator in reasoning_indicators 
                            if indicator in response.lower())
        
        # Normalize by response length
        reasoning_score = min(1.0, indicator_count / max(len(response.split()), 1))
        
        return reasoning_score
    
    async def _calculate_source_confidence(self, sources: List[str]) -> float:
        """Calculate confidence based on source quality."""
        if not sources:
            return 0.3  # Low confidence for unsourced responses
        
        source_scores = []
        
        for source in sources:
            # Score based on source reliability
            reliability_score = self._calculate_source_reliability(source)
            source_scores.append(reliability_score)
        
        return np.mean(source_scores) if source_scores else 0.3
    
    def _calculate_source_reliability(self, source: str) -> float:
        """Calculate reliability score for a source."""
        # Define reliable source patterns
        reliable_patterns = [
            r'\.edu$',  # Educational institutions
            r'\.gov$',  # Government sources
            r'wikipedia\.org',  # Wikipedia
            r'researchgate\.net',  # Research papers
            r'arxiv\.org',  # Academic papers
            r'\.org$',  # Organizations
        ]
        
        # Define unreliable source patterns
        unreliable_patterns = [
            r'blog\.',
            r'\.wordpress\.com',
            r'\.blogspot\.com',
            r'social media',
            r'forum\.'
        ]
        
        source_lower = source.lower()
        
        # Check for reliable patterns
        for pattern in reliable_patterns:
            if re.search(pattern, source_lower):
                return 0.9
        
        # Check for unreliable patterns
        for pattern in unreliable_patterns:
            if re.search(pattern, source_lower):
                return 0.3
        
        # Default score for unknown sources
        return 0.6
    
    async def _calculate_temporal_confidence(self, response: str) -> float:
        """Calculate confidence based on temporal consistency."""
        # Extract temporal references
        temporal_references = self._extract_temporal_references(response)
        
        if not temporal_references:
            return 0.7  # No temporal references
        
        # Check for temporal consistency
        consistency_score = self._check_temporal_consistency(temporal_references)
        
        return consistency_score
    
    def _extract_temporal_references(self, response: str) -> List[str]:
        """Extract temporal references from the response."""
        import re
        
        temporal_patterns = [
            r'\b\d{4}\b',  # Years
            r'\b(?:yesterday|today|tomorrow)\b',
            r'\b(?:last|next)\s+(?:week|month|year)\b',
            r'\b(?:in|during|since|until)\s+\d{4}\b'
        ]
        
        references = []
        for pattern in temporal_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            references.extend(matches)
        
        return references
    
    def _check_temporal_consistency(self, references: List[str]) -> float:
        """Check temporal consistency of references."""
        # Simple consistency check
        years = [int(ref) for ref in references if ref.isdigit() and len(ref) == 4]
        
        if not years:
            return 0.8  # No year references
        
        # Check if years are in reasonable range
        current_year = datetime.now().year
        valid_years = [year for year in years if 1900 <= year <= current_year + 10]
        
        consistency_ratio = len(valid_years) / len(years)
        
        return consistency_ratio
    
    def _calculate_overall_confidence(self, factual: float, logical: float,
                                   source: float, temporal: float) -> float:
        """Calculate overall confidence score."""
        # Weighted average of different confidence components
        weights = {
            'factual': 0.4,
            'logical': 0.3,
            'source': 0.2,
            'temporal': 0.1
        }
        
        overall_score = (
            factual * weights['factual'] +
            logical * weights['logical'] +
            source * weights['source'] +
            temporal * weights['temporal']
        )
        
        return max(0.0, min(1.0, overall_score))
    
    def _identify_uncertainty_factors(self, response: str, factual: float,
                                   logical: float, source: float) -> List[str]:
        """Identify factors contributing to uncertainty."""
        factors = []
        
        if factual < 0.6:
            factors.append("Low factual specificity")
        
        if logical < 0.6:
            factors.append("Logical inconsistencies detected")
        
        if source < 0.5:
            factors.append("Unreliable or missing sources")
        
        # Check for specific uncertainty indicators
        uncertainty_indicators = [
            'uncertain', 'unknown', 'unclear', 'ambiguous',
            'controversial', 'debated', 'disputed'
        ]
        
        for indicator in uncertainty_indicators:
            if indicator in response.lower():
                factors.append(f"Contains uncertainty indicator: {indicator}")
        
        return factors
    
    def _calculate_reliability_indicators(self, response: str, overall_score: float,
                                       uncertainty_factors: List[str]) -> Dict[str, float]:
        """Calculate detailed reliability indicators."""
        return {
            'response_length': min(1.0, len(response) / 1000),  # Normalize by expected length
            'specificity': self._calculate_specificity_score(response),
            'coherence': self._calculate_coherence_score(response),
            'source_quality': 0.7 if 'according to' in response.lower() else 0.3,
            'uncertainty_level': max(0.0, 1.0 - len(uncertainty_factors) * 0.2),
            'confidence_stability': self._calculate_confidence_stability()
        }
    
    def _calculate_confidence_stability(self) -> float:
        """Calculate confidence stability based on historical scores."""
        if len(self.confidence_history) < 2:
            return 0.8  # Default for new scorer
        
        recent_scores = [score.overall_score for score in self.confidence_history[-10:]]
        variance = np.var(recent_scores)
        
        # Lower variance = higher stability
        stability = max(0.0, 1.0 - variance)
        
        return stability
    
    def get_confidence_stats(self) -> Dict[str, Any]:
        """Get statistics about confidence scoring performance."""
        if not self.confidence_history:
            return {"total_scores": 0}
        
        scores = [score.overall_score for score in self.confidence_history]
        
        return {
            "total_scores": len(self.confidence_history),
            "average_confidence": np.mean(scores),
            "confidence_std": np.std(scores),
            "high_confidence_rate": len([s for s in scores if s > self.high_confidence_threshold]) / len(scores),
            "low_confidence_rate": len([s for s in scores if s < self.min_confidence_threshold]) / len(scores)
        } 