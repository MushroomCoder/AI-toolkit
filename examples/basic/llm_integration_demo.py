#!/usr/bin/env python3
"""
LLM Integration Demo

This demo showcases the real LLM integration capabilities of the AI Toolkit.
"""

import asyncio
import sys
import os
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from ai_toolkit.core import LLMOrchestrator, HuggingFaceLLM

async def main():
    """Run the LLM integration demo."""
    print("🤖 AI Toolkit - LLM Integration Demo")
    print("=" * 50)
    
    # Initialize the LLM orchestrator
    orchestrator = LLMOrchestrator()
    
    # Test content generation
    print("\n📝 Testing Content Generation...")
    try:
        content_result = await orchestrator.generate_content(
            prompt="Explain the basics of machine learning in simple terms",
            task_type="content_generation"
        )
        print(f"✅ Content generated successfully!")
        print(f"Generated: {content_result.content}")
        print(f"Model used: {content_result.model_used}")
        print(f"Confidence: {content_result.confidence_score}")
    except Exception as e:
        print(f"❌ Content generation failed: {e}")
    
    # Test sentiment analysis
    print("\n😊 Testing Sentiment Analysis...")
    try:
        sentiment_result = await orchestrator.analyze_text(
            text="I absolutely love this AI technology! It's amazing!",
            analysis_type="sentiment"
        )
        print(f"✅ Sentiment analysis completed!")
        print(f"Result: {sentiment_result}")
    except Exception as e:
        print(f"❌ Sentiment analysis failed: {e}")
    
    # Test text summarization
    print("\n📄 Testing Text Summarization...")
    long_text = """
    Artificial Intelligence (AI) has revolutionized the way we approach problem-solving and automation. 
    From healthcare to finance, AI systems are being deployed to improve efficiency, accuracy, and 
    decision-making processes. Machine learning algorithms can now process vast amounts of data to 
    identify patterns and make predictions that would be impossible for humans to achieve manually. 
    The integration of AI in various industries has led to significant improvements in productivity 
    and innovation, paving the way for a more intelligent and automated future.
    """
    
    try:
        summary_result = await orchestrator.analyze_text(
            text=long_text,
            analysis_type="summarization"
        )
        print(f"✅ Text summarization completed!")
        print(f"Summary: {summary_result}")
    except Exception as e:
        print(f"❌ Text summarization failed: {e}")
    
    print("\n✅ LLM Integration Demo Complete!")

if __name__ == "__main__":
    asyncio.run(main()) 