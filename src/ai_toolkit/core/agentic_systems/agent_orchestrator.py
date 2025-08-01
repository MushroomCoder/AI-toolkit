"""
Agent Orchestration System

Multi-agent coordination framework for complex AI workflows.
"""

import asyncio
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import uuid
from enum import Enum
from pydantic import BaseModel, Field
from loguru import logger

class AgentStatus(Enum):
    """Agent status enumeration."""
    IDLE = "idle"
    BUSY = "busy"
    ERROR = "error"
    COMPLETED = "completed"

class TaskPriority(Enum):
    """Task priority levels."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

@dataclass
class AgentTask:
    """Represents a task for an agent."""
    id: str
    agent_id: str
    task_type: str
    payload: Dict[str, Any]
    priority: TaskPriority
    created_at: datetime
    deadline: Optional[datetime] = None
    dependencies: List[str] = field(default_factory=list)
    status: AgentStatus = AgentStatus.IDLE
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

@dataclass
class Agent:
    """Represents an AI agent."""
    id: str
    name: str
    capabilities: List[str]
    status: AgentStatus
    current_task: Optional[AgentTask] = None
    task_history: List[AgentTask] = field(default_factory=list)
    performance_metrics: Dict[str, float] = field(default_factory=dict)

class AgentOrchestrator(BaseModel):
    """Multi-agent orchestration system."""
    
    name: str = "AgentOrchestrator"
    max_concurrent_tasks: int = 10
    task_timeout: int = 300  # seconds
    enable_load_balancing: bool = True
    enable_fault_tolerance: bool = True
    agents: Dict[str, Agent] = Field(default_factory=dict)
    tasks: Dict[str, AgentTask] = Field(default_factory=dict)
    task_queue: List[AgentTask] = Field(default_factory=list)
    completed_tasks: List[AgentTask] = Field(default_factory=list)
    workflow_history: List[Dict[str, Any]] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
    
    def register_agent(self, agent_id: str, name: str, capabilities: List[str]) -> Agent:
        """Register a new agent with the orchestrator."""
        agent = Agent(
            id=agent_id,
            name=name,
            capabilities=capabilities,
            status=AgentStatus.IDLE
        )
        self.agents[agent_id] = agent
        logger.info(f"Registered agent: {name} ({agent_id}) with capabilities: {capabilities}")
        return agent
    
    def unregister_agent(self, agent_id: str) -> bool:
        """Unregister an agent from the orchestrator."""
        if agent_id in self.agents:
            agent = self.agents[agent_id]
            if agent.status == AgentStatus.BUSY:
                logger.warning(f"Cannot unregister busy agent: {agent.name}")
                return False
            
            del self.agents[agent_id]
            logger.info(f"Unregistered agent: {agent.name} ({agent_id})")
            return True
        return False
    
    async def submit_task(self, agent_id: str, task_type: str, payload: Dict[str, Any],
                         priority: TaskPriority = TaskPriority.MEDIUM,
                         deadline: Optional[datetime] = None,
                         dependencies: Optional[List[str]] = None) -> str:
        """Submit a task to a specific agent."""
        if agent_id not in self.agents:
            raise ValueError(f"Agent {agent_id} not found")
        
        task_id = str(uuid.uuid4())
        task = AgentTask(
            id=task_id,
            agent_id=agent_id,
            task_type=task_type,
            payload=payload,
            priority=priority,
            created_at=datetime.now(),
            deadline=deadline,
            dependencies=dependencies or []
        )
        
        self.tasks[task_id] = task
        self.task_queue.append(task)
        
        # Sort queue by priority
        self.task_queue.sort(key=lambda t: (t.priority.value, t.created_at), reverse=True)
        
        logger.info(f"Submitted task {task_id} to agent {agent_id}")
        return task_id
    
    async def submit_workflow(self, workflow: Dict[str, Any]) -> str:
        """Submit a complex workflow with multiple tasks."""
        workflow_id = str(uuid.uuid4())
        workflow_tasks = []
        
        # Parse workflow definition
        for step in workflow.get("steps", []):
            agent_id = step.get("agent_id")
            task_type = step.get("task_type")
            payload = step.get("payload", {})
            priority_str = step.get("priority", "MEDIUM")
            priority = TaskPriority[priority_str]
            dependencies = step.get("dependencies", [])
            
            task_id = await self.submit_task(
                agent_id=agent_id,
                task_type=task_type,
                payload=payload,
                priority=priority,
                dependencies=dependencies
            )
            workflow_tasks.append(task_id)
        
        # Store workflow metadata
        self.workflow_history.append({
            "workflow_id": workflow_id,
            "tasks": workflow_tasks,
            "created_at": datetime.now(),
            "status": "submitted"
        })
        
        logger.info(f"Submitted workflow {workflow_id} with {len(workflow_tasks)} tasks")
        return workflow_id
    
    async def execute_tasks(self) -> None:
        """Execute pending tasks."""
        while self.task_queue:
            # Get next task
            task = self.task_queue.pop(0)
            
            # Check dependencies
            if not await self._check_dependencies(task):
                # Re-queue task if dependencies not met
                self.task_queue.append(task)
                continue
            
            # Check if agent is available
            agent = self.agents[task.agent_id]
            if agent.status != AgentStatus.IDLE:
                # Re-queue task if agent is busy
                self.task_queue.append(task)
                continue
            
            # Execute task
            await self._execute_task(task)
    
    async def _check_dependencies(self, task: AgentTask) -> bool:
        """Check if task dependencies are satisfied."""
        for dep_id in task.dependencies:
            if dep_id not in self.completed_tasks:
                return False
        return True
    
    async def _execute_task(self, task: AgentTask) -> None:
        """Execute a single task."""
        agent = self.agents[task.agent_id]
        
        # Update agent status
        agent.status = AgentStatus.BUSY
        agent.current_task = task
        task.status = AgentStatus.BUSY
        
        try:
            # Execute task based on type
            result = await self._execute_task_by_type(task)
            
            # Update task status
            task.status = AgentStatus.COMPLETED
            task.result = result
            agent.status = AgentStatus.IDLE
            agent.current_task = None
            
            # Add to completed tasks
            self.completed_tasks.append(task)
            agent.task_history.append(task)
            
            # Update performance metrics
            self._update_agent_metrics(agent, task)
            
            logger.info(f"Completed task {task.id} by agent {agent.name}")
            
        except Exception as e:
            # Handle task failure
            task.status = AgentStatus.ERROR
            task.error = str(e)
            agent.status = AgentStatus.ERROR
            
            logger.error(f"Task {task.id} failed: {e}")
            
            if self.enable_fault_tolerance:
                await self._handle_task_failure(task, agent)
    
    async def _execute_task_by_type(self, task: AgentTask) -> Dict[str, Any]:
        """Execute task based on its type."""
        task_type = task.task_type
        
        if task_type == "fact_verification":
            return await self._execute_fact_verification(task)
        elif task_type == "content_generation":
            return await self._execute_content_generation(task)
        elif task_type == "data_analysis":
            return await self._execute_data_analysis(task)
        elif task_type == "web_search":
            return await self._execute_web_search(task)
        else:
            # Default task execution
            return await self._execute_generic_task(task)
    
    async def _execute_fact_verification(self, task: AgentTask) -> Dict[str, Any]:
        """Execute fact verification task."""
        from ai.hallucination_reduction import FactVerifier
        
        verifier = FactVerifier()
        claim = task.payload.get("claim", "")
        context = task.payload.get("context")
        
        result = await verifier.verify_claim(claim, context)
        
        return {
            "verification_result": result,
            "task_type": "fact_verification",
            "execution_time": (datetime.now() - task.created_at).total_seconds()
        }
    
    async def _execute_content_generation(self, task: AgentTask) -> Dict[str, Any]:
        """Execute content generation task using real LLM."""
        from ai.llm_integration import LLMOrchestrator
        
        prompt = task.payload.get("prompt", "")
        max_length = task.payload.get("max_length", 500)
        
        try:
            # Use real LLM for content generation
            llm_orchestrator = LLMOrchestrator()
            llm_response = await llm_orchestrator.generate_content(
                prompt=prompt,
                task_type="content_generation"
            )
            
            return {
                "generated_content": llm_response.content,
                "model_used": llm_response.model_used,
                "confidence_score": llm_response.confidence_score,
                "tokens_used": llm_response.tokens_used,
                "response_time": llm_response.response_time,
                "task_type": "content_generation",
                "execution_time": (datetime.now() - task.created_at).total_seconds()
            }
        except Exception as e:
            logger.error(f"LLM content generation failed: {e}")
            # Fallback to simulated content
            generated_content = f"Generated content based on: {prompt[:100]}... (LLM failed)"
            return {
                "generated_content": generated_content,
                "model_used": "fallback",
                "confidence_score": 0.5,
                "tokens_used": 0,
                "response_time": 0,
                "task_type": "content_generation",
                "execution_time": (datetime.now() - task.created_at).total_seconds()
            }
    
    async def _execute_data_analysis(self, task: AgentTask) -> Dict[str, Any]:
        """Execute data analysis task using real LLM."""
        from ai.llm_integration import LLMOrchestrator
        
        data = task.payload.get("data", [])
        analysis_type = task.payload.get("analysis_type", "summary")
        
        try:
            # Use real LLM for data analysis
            llm_orchestrator = LLMOrchestrator()
            
            # Convert data to text for analysis
            data_text = str(data)
            
            if analysis_type == "summary":
                # Use summarization model
                result = await llm_orchestrator.analyze_text(data_text, "summarization")
                analysis_result = {
                    "count": len(data),
                    "summary": result.get("summary", f"Analyzed {len(data)} data points"),
                    "analysis_type": "summary"
                }
            elif analysis_type == "sentiment":
                # Use sentiment analysis model
                result = await llm_orchestrator.analyze_text(data_text, "sentiment")
                analysis_result = {
                    "sentiment": result.get("sentiment", "neutral"),
                    "analysis_type": "sentiment",
                    "data": data
                }
            else:
                # Use content generation for other analysis types
                prompt = f"Analyze this data with {analysis_type}: {data_text}"
                llm_response = await llm_orchestrator.generate_content(prompt)
                analysis_result = {
                    "analysis": llm_response.content,
                    "analysis_type": analysis_type,
                    "data": data
                }
            
            return {
                "analysis_result": analysis_result,
                "model_used": result.get("model_used", "unknown"),
                "task_type": "data_analysis",
                "execution_time": (datetime.now() - task.created_at).total_seconds()
            }
        except Exception as e:
            logger.error(f"LLM data analysis failed: {e}")
            # Fallback to simulated analysis
            if analysis_type == "summary":
                result = {
                    "count": len(data),
                    "summary": f"Analyzed {len(data)} data points (LLM failed)"
                }
            else:
                result = {"analysis_type": analysis_type, "data": data}
            
            return {
                "analysis_result": result,
                "model_used": "fallback",
                "task_type": "data_analysis",
                "execution_time": (datetime.now() - task.created_at).total_seconds()
            }
    
    async def _execute_web_search(self, task: AgentTask) -> Dict[str, Any]:
        """Execute web search task."""
        query = task.payload.get("query", "")
        
        # Simulate web search
        search_results = [
            {"title": f"Result for: {query}", "url": f"https://example.com/search?q={query}"},
            {"title": f"Another result for: {query}", "url": f"https://example2.com/search?q={query}"}
        ]
        
        return {
            "search_results": search_results,
            "task_type": "web_search",
            "execution_time": (datetime.now() - task.created_at).total_seconds()
        }
    
    async def _execute_generic_task(self, task: AgentTask) -> Dict[str, Any]:
        """Execute a generic task."""
        # Simulate task execution
        await asyncio.sleep(0.1)  # Simulate processing time
        
        return {
            "result": f"Executed {task.task_type}",
            "task_type": task.task_type,
            "execution_time": (datetime.now() - task.created_at).total_seconds()
        }
    
    def _update_agent_metrics(self, agent: Agent, task: AgentTask) -> None:
        """Update agent performance metrics."""
        execution_time = (datetime.now() - task.created_at).total_seconds()
        
        # Update average execution time
        if "avg_execution_time" not in agent.performance_metrics:
            agent.performance_metrics["avg_execution_time"] = execution_time
        else:
            current_avg = agent.performance_metrics["avg_execution_time"]
            task_count = len(agent.task_history)
            agent.performance_metrics["avg_execution_time"] = (
                (current_avg * (task_count - 1) + execution_time) / task_count
            )
        
        # Update success rate
        successful_tasks = len([t for t in agent.task_history if t.status == AgentStatus.COMPLETED])
        agent.performance_metrics["success_rate"] = successful_tasks / len(agent.task_history)
    
    async def _handle_task_failure(self, task: AgentTask, agent: Agent) -> None:
        """Handle task failure with fault tolerance."""
        # Try to find alternative agent
        alternative_agents = self._find_alternative_agents(task)
        
        if alternative_agents:
            # Reassign task to alternative agent
            new_agent = alternative_agents[0]
            task.agent_id = new_agent.id
            self.task_queue.append(task)
            
            logger.info(f"Reassigned failed task {task.id} to agent {new_agent.name}")
        else:
            # Mark task as permanently failed
            logger.error(f"No alternative agents found for failed task {task.id}")
    
    def _find_alternative_agents(self, task: AgentTask) -> List[Agent]:
        """Find alternative agents for a failed task."""
        required_capabilities = task.payload.get("required_capabilities", [])
        
        alternative_agents = []
        for agent in self.agents.values():
            if (agent.id != task.agent_id and 
                agent.status == AgentStatus.IDLE and
                all(cap in agent.capabilities for cap in required_capabilities)):
                alternative_agents.append(agent)
        
        # Sort by performance metrics
        alternative_agents.sort(key=lambda a: a.performance_metrics.get("success_rate", 0), reverse=True)
        
        return alternative_agents
    
    def get_orchestrator_stats(self) -> Dict[str, Any]:
        """Get orchestrator statistics."""
        total_agents = len(self.agents)
        idle_agents = len([a for a in self.agents.values() if a.status == AgentStatus.IDLE])
        busy_agents = len([a for a in self.agents.values() if a.status == AgentStatus.BUSY])
        error_agents = len([a for a in self.agents.values() if a.status == AgentStatus.ERROR])
        
        total_tasks = len(self.tasks)
        completed_tasks = len(self.completed_tasks)
        pending_tasks = len(self.task_queue)
        
        return {
            "total_agents": total_agents,
            "idle_agents": idle_agents,
            "busy_agents": busy_agents,
            "error_agents": error_agents,
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "pending_tasks": pending_tasks,
            "completion_rate": completed_tasks / max(total_tasks, 1),
            "active_workflows": len(self.workflow_history)
        }
    
    def get_agent_performance(self, agent_id: str) -> Optional[Dict[str, Any]]:
        """Get performance metrics for a specific agent."""
        if agent_id not in self.agents:
            return None
        
        agent = self.agents[agent_id]
        return {
            "agent_id": agent.id,
            "name": agent.name,
            "status": agent.status.value,
            "total_tasks": len(agent.task_history),
            "success_rate": agent.performance_metrics.get("success_rate", 0),
            "avg_execution_time": agent.performance_metrics.get("avg_execution_time", 0),
            "capabilities": agent.capabilities
        } 