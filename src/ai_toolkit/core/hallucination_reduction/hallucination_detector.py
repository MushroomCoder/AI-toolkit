"""
Hallucination Detection System

Comprehensive hallucination detection using multiple detection methods.
"""

import re
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
from pydantic import BaseModel, Field
from loguru import logger

@dataclass
class HallucinationResult:
    """Result of hallucination detection."""
    is_hallucination: bool
    confidence_score: float
    detection_methods: List[str]
    evidence: List[str]
    suggestions: List[str]
    timestamp: datetime

class HallucinationDetector(BaseModel):
    """Comprehensive hallucination detection system."""
    
    name: str = "HallucinationDetector"
    detection_threshold: float = 0.9
    enable_multiple_methods: bool = True
    detection_history: List[Any] = Field(default_factory=list)
    detection_methods: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if not self.detection_methods:
            self.detection_methods = {
                "factual_inconsistency": self._detect_factual_inconsistency,
                "logical_contradiction": self._detect_logical_contradiction,
                "source_absence": self._detect_source_absence,
                "temporal_inconsistency": self._detect_temporal_inconsistency,
                "semantic_anomaly": self._detect_semantic_anomaly
            }
    
    async def detect_hallucination(self, response: str, context: Optional[str] = None,
                                 sources: Optional[List[str]] = None) -> HallucinationResult:
        """Detect hallucinations in AI response."""
        detection_results = []
        evidence = []
        suggestions = []
        
        # Run all detection methods
        for method_name, method_func in self.detection_methods.items():
            try:
                result = await method_func(response, context, sources)
                detection_results.append(result)
                
                if result["is_hallucination"]:
                    evidence.extend(result["evidence"])
                    suggestions.extend(result["suggestions"])
                    
            except Exception as e:
                logger.warning(f"Detection method {method_name} failed: {e}")
        
        # Calculate overall confidence
        hallucination_scores = [r["confidence"] for r in detection_results if r["is_hallucination"]]
        overall_confidence = sum(hallucination_scores) / len(hallucination_scores) if hallucination_scores else 0.0
        
        # Determine if response contains hallucinations
        is_hallucination = overall_confidence >= self.detection_threshold
        
        # Get used detection methods
        used_methods = [r["method"] for r in detection_results if r["is_hallucination"]]
        
        result = HallucinationResult(
            is_hallucination=is_hallucination,
            confidence_score=overall_confidence,
            detection_methods=used_methods,
            evidence=evidence,
            suggestions=suggestions,
            timestamp=datetime.now()
        )
        
        self.detection_history.append(result)
        return result
    
    async def _detect_factual_inconsistency(self, response: str, context: Optional[str] = None,
                                          sources: Optional[List[str]] = None) -> Dict[str, Any]:
        """Detect factual inconsistencies."""
        evidence = []
        suggestions = []
        confidence = 0.0
        
        # Check for impossible claims
        impossible_patterns = [
            (r'\b\d{4}\s+in\s+\d{4}\b', "Impossible year sequence"),
            (r'\b\d+\s+degrees\s+below\s+absolute\s+zero\b', "Impossible temperature"),
            (r'\b\d+\s+times\s+faster\s+than\s+light\b', "Impossible speed"),
            (r'\b\d+\s+times\s+the\s+size\s+of\s+the\s+universe\b', "Impossible size")
        ]
        
        for pattern, description in impossible_patterns:
            import re
            if re.search(pattern, response, re.IGNORECASE):
                evidence.append(f"{description}: {pattern}")
                confidence += 0.3
                suggestions.append("Verify factual claims against reliable sources")
        
        # Check for contradictory statements
        contradictions = self._find_contradictions(response)
        if contradictions:
            evidence.extend(contradictions)
            confidence += 0.2
            suggestions.append("Resolve contradictory statements")
        
        return {
            "method": "factual_inconsistency",
            "is_hallucination": confidence > 0.5,
            "confidence": min(1.0, confidence),
            "evidence": evidence,
            "suggestions": suggestions
        }
    
    def _find_contradictions(self, response: str) -> List[str]:
        """Find contradictory statements in response."""
        contradictions = []
        
        # Common contradiction pairs
        contradiction_pairs = [
            ("always", "never"),
            ("all", "none"),
            ("every", "no"),
            ("true", "false"),
            ("correct", "incorrect"),
            ("increased", "decreased"),
            ("larger", "smaller")
        ]
        
        response_lower = response.lower()
        
        for word1, word2 in contradiction_pairs:
            if word1 in response_lower and word2 in response_lower:
                # Check if they're in the same sentence
                sentences = response.split('.')
                for sentence in sentences:
                    if word1 in sentence.lower() and word2 in sentence.lower():
                        contradictions.append(f"Contradiction: '{word1}' and '{word2}' in same context")
                        break
        
        return contradictions
    
    async def _detect_logical_contradiction(self, response: str, context: Optional[str] = None,
                                          sources: Optional[List[str]] = None) -> Dict[str, Any]:
        """Detect logical contradictions."""
        evidence = []
        suggestions = []
        confidence = 0.0
        
        # Check for logical fallacies
        logical_fallacies = [
            (r'\bif\s+.*\s+then\s+.*\s+but\s+.*\s+is\s+not\b', "Conditional logic error"),
            (r'\b.*\s+is\s+.*\s+because\s+.*\s+is\s+.*\b', "Circular reasoning"),
            (r'\beveryone\s+knows\s+.*\s+therefore\b', "Appeal to common belief")
        ]
        
        for pattern, description in logical_fallacies:
            import re
            if re.search(pattern, response, re.IGNORECASE):
                evidence.append(f"{description}: {pattern}")
                confidence += 0.2
                suggestions.append("Review logical reasoning")
        
        return {
            "method": "logical_contradiction",
            "is_hallucination": confidence > 0.5,
            "confidence": min(1.0, confidence),
            "evidence": evidence,
            "suggestions": suggestions
        }
    
    async def _detect_source_absence(self, response: str, context: Optional[str] = None,
                                   sources: Optional[List[str]] = None) -> Dict[str, Any]:
        """Detect absence of source citations."""
        evidence = []
        suggestions = []
        confidence = 0.0
        
        # Check for factual claims without citations
        factual_indicators = [
            r'\b\d{4}\b',  # Years
            r'\b\d+\.?\d*\s+(?:km|m|s|kg|°C|%)\b',  # Measurements
            r'\b(?:population|temperature|distance|speed)\s+(?:of|is|are)\s+[^.]*\.'  # Specific facts
        ]
        
        citation_patterns = [
            r'according to',
            r'as stated by',
            r'research shows',
            r'studies indicate',
            r'\[.*?\]',  # Bracketed citations
            r'\(.*?\)'   # Parenthetical citations
        ]
        
        import re
        
        # Count factual claims
        factual_claims = 0
        for pattern in factual_indicators:
            factual_claims += len(re.findall(pattern, response, re.IGNORECASE))
        
        # Count citations
        citations = 0
        for pattern in citation_patterns:
            citations += len(re.findall(pattern, response, re.IGNORECASE))
        
        # For portfolio assistant, be more lenient with citations
        # Only flag if there are many specific factual claims without any context
        if factual_claims > 3 and citations == 0:
            evidence.append(f"Contains {factual_claims} factual claims without citations")
            confidence += 0.2
            suggestions.append("Add source citations for factual claims")
        
        if factual_claims > citations * 2 and factual_claims > 2:
            evidence.append(f"More factual claims ({factual_claims}) than citations ({citations})")
            confidence += 0.1
            suggestions.append("Ensure all factual claims are properly cited")
        
        return {
            "method": "source_absence",
            "is_hallucination": confidence > 0.5,
            "confidence": min(1.0, confidence),
            "evidence": evidence,
            "suggestions": suggestions
        }
    
    async def _detect_temporal_inconsistency(self, response: str, context: Optional[str] = None,
                                           sources: Optional[List[str]] = None) -> Dict[str, Any]:
        """Detect temporal inconsistencies."""
        evidence = []
        suggestions = []
        confidence = 0.0
        
        # Check for impossible temporal sequences
        current_year = datetime.now().year
        
        import re
        years = re.findall(r'\b\d{4}\b', response)
        
        if years:
            years = [int(year) for year in years]
            
            # Check for future events in past tense
            future_years = [year for year in years if year > current_year]
            if future_years:
                evidence.append(f"References to future years in past context: {future_years}")
                confidence += 0.3
                suggestions.append("Verify temporal consistency of events")
            
            # Check for impossible year sequences
            if len(years) > 1:
                sorted_years = sorted(years)
                if sorted_years != years:
                    evidence.append("Years mentioned in incorrect chronological order")
                    confidence += 0.2
                    suggestions.append("Ensure chronological accuracy")
        
        return {
            "method": "temporal_inconsistency",
            "is_hallucination": confidence > 0.5,
            "confidence": min(1.0, confidence),
            "evidence": evidence,
            "suggestions": suggestions
        }
    
    async def _detect_semantic_anomaly(self, response: str, context: Optional[str] = None,
                                      sources: Optional[List[str]] = None) -> Dict[str, Any]:
        """Detect semantic anomalies."""
        evidence = []
        suggestions = []
        confidence = 0.0
        
        # Check for nonsensical combinations
        semantic_anomalies = [
            (r'\b\d+\s+degrees\s+celsius\s+in\s+kelvin\b', "Incorrect temperature conversion"),
            (r'\b\d+\s+kilometers\s+per\s+hour\s+in\s+miles\b', "Incorrect unit conversion"),
            (r'\b\d+\s+percent\s+of\s+\d+\s+equals\s+\d+\b', "Mathematical error"),
            (r'\b\d+\s+times\s+\d+\s+equals\s+\d+\b', "Mathematical error")
        ]
        
        for pattern, description in semantic_anomalies:
            import re
            if re.search(pattern, response, re.IGNORECASE):
                evidence.append(f"{description}: {pattern}")
                confidence += 0.2
                suggestions.append("Verify mathematical calculations")
        
        # Check for context mismatch
        if context and response:
            # Handle context as string or dict
            if isinstance(context, dict):
                context_str = str(context)
            else:
                context_str = str(context)
            
            try:
                context_words = set(context_str.lower().split())
                response_words = set(response.lower().split())
                
                # Check for topic drift
                common_words = context_words.intersection(response_words)
                if len(common_words) < len(context_words) * 0.1:  # Less than 10% overlap
                    evidence.append("Response appears unrelated to context")
                    confidence += 0.3
                    suggestions.append("Ensure response addresses the given context")
            except Exception as e:
                # Skip context comparison if there's an error
                pass
        
        return {
            "method": "semantic_anomaly",
            "is_hallucination": confidence > 0.5,
            "confidence": min(1.0, confidence),
            "evidence": evidence,
            "suggestions": suggestions
        }
    
    def get_detection_stats(self) -> Dict[str, Any]:
        """Get statistics about hallucination detection performance."""
        if not self.detection_history:
            return {"total_detections": 0}
        
        total_detections = len(self.detection_history)
        hallucination_count = len([r for r in self.detection_history if r.is_hallucination])
        avg_confidence = sum(r.confidence_score for r in self.detection_history) / total_detections
        
        # Method usage statistics
        method_usage = {}
        for result in self.detection_history:
            for method in result.detection_methods:
                method_usage[method] = method_usage.get(method, 0) + 1
        
        return {
            "total_detections": total_detections,
            "hallucination_count": hallucination_count,
            "detection_rate": hallucination_count / total_detections,
            "average_confidence": avg_confidence,
            "method_usage": method_usage
        } 