#!/usr/bin/env python3
"""
Hallucination Detection Demo

This demo showcases the hallucination reduction capabilities of the AI Toolkit.
"""

import asyncio
import sys
import os
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from ai_toolkit.core import (
    FactVerifier,
    ConfidenceScorer,
    SourceAttributor,
    GroundingChecker,
    HallucinationDetector
)

async def main():
    """Run the hallucination detection demo."""
    print("🤖 AI Toolkit - Hallucination Detection Demo")
    print("=" * 50)
    
    # Initialize components
    fact_verifier = FactVerifier()
    confidence_scorer = ConfidenceScorer()
    source_attributor = SourceAttributor()
    grounding_checker = GroundingChecker()
    hallucination_detector = HallucinationDetector()
    
    # Test cases
    test_cases = [
        {
            "text": "The Earth is flat and NASA has been hiding this fact for decades.",
            "expected": "hallucination"
        },
        {
            "text": "The Earth is approximately 93 million miles from the Sun.",
            "expected": "factual"
        },
        {
            "text": "AI systems can process information faster than humans.",
            "expected": "factual"
        },
        {
            "text": "Dinosaurs still roam the Earth in secret locations.",
            "expected": "hallucination"
        }
    ]
    
    print("\n🔍 Testing Hallucination Detection...")
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Text: {case['text']}")
        print(f"Expected: {case['expected']}")
        
        # Run detection
        result = await hallucination_detector.detect_hallucination(case['text'])
        
        print(f"Detected: {result.is_hallucination}")
        print(f"Confidence: {result.confidence_score:.2f}")
        print(f"Evidence: {result.evidence}")
        print(f"Suggestions: {result.suggestions}")
    
    print("\n✅ Hallucination Detection Demo Complete!")

if __name__ == "__main__":
    asyncio.run(main()) 