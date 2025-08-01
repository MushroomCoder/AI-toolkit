"""
Workflow Automation System

Task decomposition and execution pipelines for complex workflows.
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import asyncio
from enum import Enum
from pydantic import BaseModel, Field
from loguru import logger

class WorkflowStatus(Enum):
    """Workflow status enumeration."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

@dataclass
class WorkflowStep:
    """Represents a step in a workflow."""
    id: str
    name: str
    task_type: str
    parameters: Dict[str, Any]
    dependencies: List[str] = field(default_factory=list)
    timeout: int = 300
    retry_count: int = 3
    status: WorkflowStatus = WorkflowStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

@dataclass
class Workflow:
    """Represents a complete workflow."""
    id: str
    name: str
    description: str
    steps: List[WorkflowStep]
    status: WorkflowStatus = WorkflowStatus.PENDING
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

class WorkflowAutomator(BaseModel):
    """Workflow automation system for complex task execution."""
    
    name: str = "WorkflowAutomator"
    max_concurrent_workflows: int = 5
    default_timeout: int = 3600  # 1 hour
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        self.workflows: Dict[str, Workflow] = {}
        self.execution_history = []
        self.task_handlers: Dict[str, Callable] = {}
    
    def register_task_handler(self, task_type: str, handler: Callable) -> None:
        """Register a task handler for a specific task type."""
        self.task_handlers[task_type] = handler
        logger.info(f"Registered task handler: {task_type}")
    
    def create_workflow(self, name: str, description: str, steps: List[Dict[str, Any]]) -> str:
        """Create a new workflow."""
        import uuid
        
        workflow_id = str(uuid.uuid4())
        
        # Convert step definitions to WorkflowStep objects
        workflow_steps = []
        for step_def in steps:
            step = WorkflowStep(
                id=step_def["id"],
                name=step_def["name"],
                task_type=step_def["task_type"],
                parameters=step_def.get("parameters", {}),
                dependencies=step_def.get("dependencies", []),
                timeout=step_def.get("timeout", self.default_timeout),
                retry_count=step_def.get("retry_count", 3)
            )
            workflow_steps.append(step)
        
        workflow = Workflow(
            id=workflow_id,
            name=name,
            description=description,
            steps=workflow_steps
        )
        
        self.workflows[workflow_id] = workflow
        logger.info(f"Created workflow: {name} ({workflow_id})")
        
        return workflow_id
    
    async def execute_workflow(self, workflow_id: str) -> Dict[str, Any]:
        """Execute a workflow."""
        if workflow_id not in self.workflows:
            raise ValueError(f"Workflow {workflow_id} not found")
        
        workflow = self.workflows[workflow_id]
        workflow.status = WorkflowStatus.RUNNING
        workflow.started_at = datetime.now()
        
        logger.info(f"Starting workflow: {workflow.name}")
        
        try:
            # Execute steps in dependency order
            completed_steps = set()
            step_results = {}
            
            while len(completed_steps) < len(workflow.steps):
                # Find steps that can be executed
                executable_steps = []
                for step in workflow.steps:
                    if (step.id not in completed_steps and 
                        all(dep in completed_steps for dep in step.dependencies)):
                        executable_steps.append(step)
                
                if not executable_steps:
                    # Check for circular dependencies
                    remaining_steps = [s.id for s in workflow.steps if s.id not in completed_steps]
                    if remaining_steps:
                        raise ValueError(f"Circular dependency detected: {remaining_steps}")
                    break
                
                # Execute executable steps in parallel
                step_tasks = []
                for step in executable_steps:
                    task = self._execute_step(step, step_results)
                    step_tasks.append(task)
                
                # Wait for all steps to complete
                step_results_batch = await asyncio.gather(*step_tasks, return_exceptions=True)
                
                # Process results
                for i, result in enumerate(step_results_batch):
                    step = executable_steps[i]
                    if isinstance(result, Exception):
                        step.status = WorkflowStatus.FAILED
                        step.error = str(result)
                        step.end_time = datetime.now()
                        
                        # Handle step failure
                        if step.retry_count > 0:
                            step.retry_count -= 1
                            step.status = WorkflowStatus.PENDING
                            step.error = None
                            step.start_time = None
                            step.end_time = None
                        else:
                            workflow.status = WorkflowStatus.FAILED
                            workflow.completed_at = datetime.now()
                            raise result
                    else:
                        step.status = WorkflowStatus.COMPLETED
                        step.result = result
                        step.end_time = datetime.now()
                        completed_steps.add(step.id)
                        step_results[step.id] = result
            
            # Workflow completed successfully
            workflow.status = WorkflowStatus.COMPLETED
            workflow.completed_at = datetime.now()
            
            logger.info(f"Workflow completed: {workflow.name}")
            
            return {
                "workflow_id": workflow_id,
                "status": "completed",
                "step_results": step_results,
                "execution_time": (workflow.completed_at - workflow.started_at).total_seconds()
            }
            
        except Exception as e:
            workflow.status = WorkflowStatus.FAILED
            workflow.completed_at = datetime.now()
            
            logger.error(f"Workflow failed: {workflow.name} - {e}")
            
            return {
                "workflow_id": workflow_id,
                "status": "failed",
                "error": str(e),
                "execution_time": (workflow.completed_at - workflow.started_at).total_seconds()
            }
    
    async def _execute_step(self, step: WorkflowStep, step_results: Dict[str, Any]) -> Any:
        """Execute a single workflow step."""
        step.status = WorkflowStatus.RUNNING
        step.start_time = datetime.now()
        
        logger.info(f"Executing step: {step.name}")
        
        try:
            # Get task handler
            if step.task_type not in self.task_handlers:
                raise ValueError(f"No handler registered for task type: {step.task_type}")
            
            handler = self.task_handlers[step.task_type]
            
            # Prepare parameters with step results
            parameters = step.parameters.copy()
            for key, value in parameters.items():
                if isinstance(value, str) and value.startswith("$"):
                    # Reference to previous step result
                    ref_step_id = value[1:]  # Remove $
                    if ref_step_id in step_results:
                        parameters[key] = step_results[ref_step_id]
            
            # Execute task with timeout
            if asyncio.iscoroutinefunction(handler):
                result = await asyncio.wait_for(
                    handler(**parameters),
                    timeout=step.timeout
                )
            else:
                # Run synchronous handler in executor
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: handler(**parameters)
                )
            
            return result
            
        except asyncio.TimeoutError:
            raise TimeoutError(f"Step {step.name} timed out after {step.timeout} seconds")
        except Exception as e:
            raise e
    
    def get_workflow_status(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get status of a workflow."""
        if workflow_id not in self.workflows:
            return None
        
        workflow = self.workflows[workflow_id]
        
        # Calculate step statistics
        total_steps = len(workflow.steps)
        completed_steps = len([s for s in workflow.steps if s.status == WorkflowStatus.COMPLETED])
        failed_steps = len([s for s in workflow.steps if s.status == WorkflowStatus.FAILED])
        running_steps = len([s for s in workflow.steps if s.status == WorkflowStatus.RUNNING])
        
        return {
            "workflow_id": workflow_id,
            "name": workflow.name,
            "status": workflow.status.value,
            "total_steps": total_steps,
            "completed_steps": completed_steps,
            "failed_steps": failed_steps,
            "running_steps": running_steps,
            "progress": completed_steps / total_steps if total_steps > 0 else 0,
            "created_at": workflow.created_at.isoformat(),
            "started_at": workflow.started_at.isoformat() if workflow.started_at else None,
            "completed_at": workflow.completed_at.isoformat() if workflow.completed_at else None
        }
    
    def cancel_workflow(self, workflow_id: str) -> bool:
        """Cancel a running workflow."""
        if workflow_id not in self.workflows:
            return False
        
        workflow = self.workflows[workflow_id]
        
        if workflow.status == WorkflowStatus.RUNNING:
            workflow.status = WorkflowStatus.CANCELLED
            workflow.completed_at = datetime.now()
            
            # Cancel running steps
            for step in workflow.steps:
                if step.status == WorkflowStatus.RUNNING:
                    step.status = WorkflowStatus.CANCELLED
                    step.end_time = datetime.now()
            
            logger.info(f"Cancelled workflow: {workflow.name}")
            return True
        
        return False
    
    def get_automation_stats(self) -> Dict[str, Any]:
        """Get statistics about workflow automation performance."""
        total_workflows = len(self.workflows)
        
        # Status distribution
        status_distribution = {}
        for workflow in self.workflows.values():
            status = workflow.status.value
            status_distribution[status] = status_distribution.get(status, 0) + 1
        
        # Average execution time
        completed_workflows = [w for w in self.workflows.values() 
                            if w.status == WorkflowStatus.COMPLETED and w.completed_at]
        
        avg_execution_time = 0
        if completed_workflows:
            execution_times = [(w.completed_at - w.started_at).total_seconds() 
                             for w in completed_workflows]
            avg_execution_time = sum(execution_times) / len(execution_times)
        
        return {
            "total_workflows": total_workflows,
            "status_distribution": status_distribution,
            "average_execution_time": avg_execution_time,
            "registered_task_types": list(self.task_handlers.keys())
        } 