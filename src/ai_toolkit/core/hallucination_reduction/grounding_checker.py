"""
Grounding Checker

Real-time fact-checking and grounding mechanisms for AI responses.
"""

import re
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
from pydantic import BaseModel, Field
from loguru import logger

@dataclass
class GroundingResult:
    """Result of grounding check."""
    is_grounded: bool
    grounding_score: float
    supporting_evidence: List[str]
    contradicting_evidence: List[str]
    uncertainty_factors: List[str]
    recommendations: List[str]
    timestamp: datetime

class GroundingChecker(BaseModel):
    """Real-time grounding checker for AI responses."""
    
    name: str = "GroundingChecker"
    grounding_threshold: float = 0.7
    enable_real_time_checking: bool = True
    grounding_history: List[Any] = Field(default_factory=list)
    fact_database: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if not self.fact_database:
            self.fact_database = self._initialize_fact_database()
    
    def _initialize_fact_database(self) -> Dict[str, Any]:
        """Initialize fact database with common knowledge."""
        return {
            "current_year": datetime.now().year,
            "common_facts": {
                "earth_radius": "6,371 km",
                "speed_of_light": "299,792,458 m/s",
                "pi": "3.14159",
                "gravity": "9.81 m/s²"
            },
            "verification_sources": [
                "wikipedia.org",
                "britannica.com",
                "nasa.gov",
                "who.int"
            ]
        }
    
    async def check_grounding(self, response: str, context: Optional[str] = None) -> GroundingResult:
        """Check if a response is properly grounded in facts."""
        # Extract factual claims
        factual_claims = self._extract_factual_claims(response)
        
        # Check each claim
        grounding_scores = []
        supporting_evidence = []
        contradicting_evidence = []
        uncertainty_factors = []
        
        for claim in factual_claims:
            claim_result = await self._check_claim_grounding(claim, context)
            grounding_scores.append(claim_result["score"])
            
            if claim_result["is_supported"]:
                supporting_evidence.extend(claim_result["evidence"])
            else:
                contradicting_evidence.extend(claim_result["evidence"])
            
            uncertainty_factors.extend(claim_result["uncertainty"])
        
        # Calculate overall grounding score
        overall_score = sum(grounding_scores) / len(grounding_scores) if grounding_scores else 0.5
        
        # Determine if response is grounded
        is_grounded = overall_score >= self.grounding_threshold
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            overall_score, supporting_evidence, contradicting_evidence, uncertainty_factors
        )
        
        result = GroundingResult(
            is_grounded=is_grounded,
            grounding_score=overall_score,
            supporting_evidence=supporting_evidence,
            contradicting_evidence=contradicting_evidence,
            uncertainty_factors=uncertainty_factors,
            recommendations=recommendations,
            timestamp=datetime.now()
        )
        
        self.grounding_history.append(result)
        return result
    
    def _extract_factual_claims(self, response: str) -> List[str]:
        """Extract factual claims from response."""
        import re
        
        # Patterns for factual statements
        factual_patterns = [
            r'\b\d{4}\b',  # Years
            r'\b\d+\.?\d*\s+(?:km|m|s|kg|°C|%)\b',  # Measurements
            r'\b(?:is|are|was|were)\s+(?:the|a|an)\s+[^.]*\.',  # Statements
            r'\b(?:according to|research shows|studies indicate)\b[^.]*\.',  # Citations
            r'\b(?:population|temperature|distance|speed)\s+(?:of|is|are)\s+[^.]*\.'  # Specific facts
        ]
        
        claims = []
        for pattern in factual_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            claims.extend(matches)
        
        return list(set(claims))  # Remove duplicates
    
    async def _check_claim_grounding(self, claim: str, context: Optional[str] = None) -> Dict[str, Any]:
        """Check grounding for a specific claim."""
        # Check against fact database
        db_check = self._check_against_database(claim)
        
        # Check for hedging language
        hedging_check = self._check_hedging_language(claim)
        
        # Check for source citations
        citation_check = self._check_source_citations(claim)
        
        # Calculate grounding score
        score = self._calculate_claim_score(db_check, hedging_check, citation_check)
        
        return {
            "score": score,
            "is_supported": score > 0.6,
            "evidence": db_check["evidence"],
            "uncertainty": hedging_check["uncertainty_factors"]
        }
    
    def _check_against_database(self, claim: str) -> Dict[str, Any]:
        """Check claim against fact database."""
        evidence = []
        is_supported = False
        
        # Check against common facts
        for fact_name, fact_value in self.fact_database["common_facts"].items():
            if fact_name.lower() in claim.lower() or fact_value in claim:
                evidence.append(f"Matches known fact: {fact_name} = {fact_value}")
                is_supported = True
        
        # Check for current year references
        current_year = self.fact_database["current_year"]
        if str(current_year) in claim:
            evidence.append(f"Current year reference: {current_year}")
            is_supported = True
        
        return {
            "is_supported": is_supported,
            "evidence": evidence
        }
    
    def _check_hedging_language(self, claim: str) -> Dict[str, Any]:
        """Check for hedging language that indicates uncertainty."""
        hedging_phrases = [
            'might', 'could', 'possibly', 'perhaps', 'maybe',
            'it seems', 'appears to', 'likely', 'probably',
            'I think', 'I believe', 'in my opinion'
        ]
        
        uncertainty_factors = []
        claim_lower = claim.lower()
        
        for phrase in hedging_phrases:
            if phrase in claim_lower:
                uncertainty_factors.append(f"Contains hedging: '{phrase}'")
        
        return {
            "uncertainty_factors": uncertainty_factors,
            "hedging_score": len(uncertainty_factors) * 0.2
        }
    
    def _check_source_citations(self, claim: str) -> Dict[str, Any]:
        """Check for source citations in the claim."""
        citation_patterns = [
            r'according to',
            r'as stated by',
            r'research shows',
            r'studies indicate',
            r'\[.*?\]',  # Bracketed citations
            r'\(.*?\)'   # Parenthetical citations
        ]
        
        citations_found = []
        for pattern in citation_patterns:
            import re
            if re.search(pattern, claim, re.IGNORECASE):
                citations_found.append(f"Contains citation: {pattern}")
        
        return {
            "citations": citations_found,
            "citation_score": min(0.3, len(citations_found) * 0.1)
        }
    
    def _calculate_claim_score(self, db_check: Dict[str, Any], 
                             hedging_check: Dict[str, Any], 
                             citation_check: Dict[str, Any]) -> float:
        """Calculate grounding score for a claim."""
        base_score = 0.5
        
        # Database check bonus
        if db_check["is_supported"]:
            base_score += 0.3
        
        # Citation bonus
        base_score += citation_check["citation_score"]
        
        # Hedging penalty
        base_score -= hedging_check["hedging_score"]
        
        return max(0.0, min(1.0, base_score))
    
    def _generate_recommendations(self, score: float, supporting: List[str], 
                                contradicting: List[str], uncertainty: List[str]) -> List[str]:
        """Generate recommendations for improving grounding."""
        recommendations = []
        
        if score < 0.5:
            recommendations.append("Add specific factual claims with citations")
            recommendations.append("Provide concrete numbers and measurements")
        
        if contradicting:
            recommendations.append("Verify claims against reliable sources")
            recommendations.append("Cross-reference information from multiple sources")
        
        if uncertainty:
            recommendations.append("Reduce hedging language for factual statements")
            recommendations.append("Use more definitive language when facts are known")
        
        if not supporting:
            recommendations.append("Include supporting evidence for claims")
            recommendations.append("Cite authoritative sources")
        
        return recommendations
    
    def get_grounding_stats(self) -> Dict[str, Any]:
        """Get statistics about grounding performance."""
        if not self.grounding_history:
            return {"total_checks": 0}
        
        total_checks = len(self.grounding_history)
        grounded_responses = len([r for r in self.grounding_history if r.is_grounded])
        avg_score = sum(r.grounding_score for r in self.grounding_history) / total_checks
        
        return {
            "total_checks": total_checks,
            "grounded_responses": grounded_responses,
            "grounding_rate": grounded_responses / total_checks,
            "average_score": avg_score
        } 