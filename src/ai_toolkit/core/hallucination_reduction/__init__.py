"""
Hallucination Reduction Toolkit

This module provides comprehensive tools for detecting and reducing AI hallucinations
through multi-source verification, confidence scoring, and grounding mechanisms.
"""

from .fact_verifier import FactVerifier
from .confidence_scorer import ConfidenceScorer
from .source_attributor import SourceAttributor
from .grounding_checker import GroundingChecker
from .hallucination_detector import HallucinationDetector

__version__ = "1.0.0"
__all__ = [
    "FactVerifier",
    "ConfidenceScorer", 
    "SourceAttributor",
    "GroundingChecker",
    "HallucinationDetector"
] 