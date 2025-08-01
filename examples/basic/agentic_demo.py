#!/usr/bin/env python3
"""
Agentic Systems Demo

This demo showcases the multi-agent coordination capabilities of the AI Toolkit.
"""

import asyncio
import sys
import os
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from ai_toolkit.core import AgentOrchestrator

async def main():
    """Run the agentic systems demo."""
    print("🤖 AI Toolkit - Agentic Systems Demo")
    print("=" * 50)
    
    # Initialize the agent orchestrator
    orchestrator = AgentOrchestrator()
    
    # Register agents
    orchestrator.register_agent("content_agent", "Content Generation Agent", ["content_generation", "data_analysis"])
    orchestrator.register_agent("analysis_agent", "Data Analysis Agent", ["data_analysis", "fact_verification"])
    
    # Define tasks
    tasks = [
        {
            "task_type": "content_generation",
            "payload": {
                "prompt": "Explain the benefits of artificial intelligence in healthcare",
                "max_length": 200
            }
        },
        {
            "task_type": "data_analysis",
            "payload": {
                "data": "AI adoption in healthcare has increased by 40% in the last 5 years. Patient satisfaction scores improved by 25% with AI-assisted diagnosis.",
                "analysis_type": "summarization"
            }
        },
        {
            "task_type": "content_generation",
            "payload": {
                "prompt": "Write a brief overview of machine learning applications",
                "max_length": 150
            }
        }
    ]
    
    print("\n🚀 Executing Multi-Agent Tasks...")
    
    for i, task in enumerate(tasks, 1):
        print(f"\n--- Task {i}: {task['task_type']} ---")
        
        try:
            task_id = await orchestrator.submit_task(
                agent_id="content_agent",
                task_type=task['task_type'],
                payload=task['payload']
            )
            print(f"✅ Task submitted successfully! Task ID: {task_id}")
            
            # Simulate task execution
            await asyncio.sleep(1)
            print(f"Task result: Task {task_id} completed")
        except Exception as e:
            print(f"❌ Task failed: {e}")
    
    print("\n✅ Agentic Systems Demo Complete!")

if __name__ == "__main__":
    asyncio.run(main()) 