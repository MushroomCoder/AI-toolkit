"""
Tool Integration System

Seamless integration with external APIs and databases for agentic systems.
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
from datetime import datetime
import asyncio
import aiohttp
from pydantic import BaseModel, Field
from loguru import logger

@dataclass
class Tool:
    """Represents an integrated tool."""
    name: str
    description: str
    function: Callable
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    is_async: bool = False
    timeout: int = 30

@dataclass
class ToolResult:
    """Result of tool execution."""
    success: bool
    data: Any
    error: Optional[str] = None
    execution_time: float = 0.0
    metadata: Dict[str, Any] = None

class ToolIntegrator(BaseModel):
    """Tool integration system for external APIs and databases."""
    
    name: str = "ToolIntegrator"
    max_concurrent_tools: int = 10
    default_timeout: int = 30
    tools: Dict[str, Any] = Field(default_factory=dict)
    execution_history: List[Any] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if not self.tools:
            self.tools = {}
        if not self.execution_history:
            self.execution_history = []
    
    def register_tool(self, tool: Tool) -> None:
        """Register a new tool with the integrator."""
        self.tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")
    
    def unregister_tool(self, tool_name: str) -> bool:
        """Unregister a tool from the integrator."""
        if tool_name in self.tools:
            del self.tools[tool_name]
            logger.info(f"Unregistered tool: {tool_name}")
            return True
        return False
    
    async def execute_tool(self, tool_name: str, **kwargs) -> ToolResult:
        """Execute a tool with given parameters."""
        if tool_name not in self.tools:
            return ToolResult(
                success=False,
                data=None,
                error=f"Tool '{tool_name}' not found"
            )
        
        tool = self.tools[tool_name]
        start_time = datetime.now()
        
        try:
            # Validate input parameters
            if not self._validate_input(tool, kwargs):
                return ToolResult(
                    success=False,
                    data=None,
                    error="Invalid input parameters"
                )
            
            # Execute tool
            if tool.is_async:
                result = await tool.function(**kwargs)
            else:
                # Run synchronous function in executor
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, tool.function, **kwargs)
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Validate output
            if not self._validate_output(tool, result):
                return ToolResult(
                    success=False,
                    data=result,
                    error="Invalid output format",
                    execution_time=execution_time
                )
            
            tool_result = ToolResult(
                success=True,
                data=result,
                execution_time=execution_time,
                metadata={"tool_name": tool_name}
            )
            
            self.execution_history.append(tool_result)
            return tool_result
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            return ToolResult(
                success=False,
                data=None,
                error=str(e),
                execution_time=execution_time
            )
    
    def _validate_input(self, tool: Tool, kwargs: Dict[str, Any]) -> bool:
        """Validate input parameters against tool schema."""
        # Simple validation - in production, use JSON Schema
        required_params = tool.input_schema.get("required", [])
        
        for param in required_params:
            if param not in kwargs:
                return False
        
        return True
    
    def _validate_output(self, tool: Tool, result: Any) -> bool:
        """Validate output against tool schema."""
        # Simple validation - in production, use JSON Schema
        expected_type = tool.output_schema.get("type")
        
        if expected_type == "string" and not isinstance(result, str):
            return False
        elif expected_type == "number" and not isinstance(result, (int, float)):
            return False
        elif expected_type == "object" and not isinstance(result, dict):
            return False
        elif expected_type == "array" and not isinstance(result, list):
            return False
        
        return True
    
    async def execute_tools_parallel(self, tool_calls: List[Dict[str, Any]]) -> List[ToolResult]:
        """Execute multiple tools in parallel."""
        tasks = []
        
        for tool_call in tool_calls:
            tool_name = tool_call["tool_name"]
            kwargs = tool_call.get("parameters", {})
            
            task = self.execute_tool(tool_name, **kwargs)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        tool_results = []
        for result in results:
            if isinstance(result, Exception):
                tool_results.append(ToolResult(
                    success=False,
                    data=None,
                    error=str(result)
                ))
            else:
                tool_results.append(result)
        
        return tool_results
    
    def get_tool_info(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific tool."""
        if tool_name not in self.tools:
            return None
        
        tool = self.tools[tool_name]
        return {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.input_schema,
            "output_schema": tool.output_schema,
            "is_async": tool.is_async,
            "timeout": tool.timeout
        }
    
    def list_tools(self) -> List[Dict[str, Any]]:
        """List all available tools."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "is_async": tool.is_async
            }
            for tool in self.tools.values()
        ]
    
    def get_integration_stats(self) -> Dict[str, Any]:
        """Get statistics about tool integration performance."""
        if not self.execution_history:
            return {"total_executions": 0}
        
        total_executions = len(self.execution_history)
        successful_executions = len([r for r in self.execution_history if r.success])
        avg_execution_time = sum(r.execution_time for r in self.execution_history) / total_executions
        
        return {
            "total_executions": total_executions,
            "successful_executions": successful_executions,
            "success_rate": successful_executions / total_executions,
            "average_execution_time": avg_execution_time,
            "total_tools": len(self.tools)
        } 