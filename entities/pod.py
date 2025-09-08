"""Pod class representing Pods in Kubernetes, optimized for simplified scheduler.

Path: simplified_scheduler/entities/pod.py
"""

from typing import Optional, Dict, List, Union, Any


class Pod:
    """Represents a Pod in Kubernetes, optimized for simplified scheduler.
    
    Attributes:
        name: Pod name
        cpu_request: CPU request (number of cores)
        memory_request: Memory request (MB)
        gpu_request: GPU request quantity
        priority: Priority
        namespace: Namespace
        node: Assigned node
        status: Pod status
    """
    
    def __init__(self, 
                 name: str, 
                 cpu_request: float, 
                 memory_request: int, 
                 gpu_request: int = 0, 
                 priority: int = 0, 
                 namespace: str = 'default'):
        """Initialize Pod.
        
        Args:
            name: Pod name
            cpu_request: CPU request (number of cores)
            memory_request: Memory request (MB)
            gpu_request: GPU request quantity, default is 0
            priority: Priority, default is 0
            namespace: Namespace, default is 'default'
        """
        self.name = name
        self.cpu_request = cpu_request
        self.memory_request = memory_request
        self.gpu_request = gpu_request
        self.priority = priority
        self.namespace = namespace
        
        self.node = None
        self.status = 'Pending'
    
    def get_resource_requests(self) -> Dict[str, Union[float, int]]:
        """Get Pod's resource requests.
        
        Returns:
            dict: Dictionary containing CPU, memory and GPU requests
        """
        return {
            'cpu': self.cpu_request,
            'memory': self.memory_request,
            'gpu': self.gpu_request
        }
    
    def get_state_vector(self, max_capacities=None) -> List[float]:
        """Get 3-dimensional vector representation of Pod state for RL environment.
        
        Args:
            max_capacities: Maximum capacity dictionary in cluster for normalization, format: {'cpu': float, 'memory': int, 'gpu': int}
            
        Returns:
            List[float]: 3-dimensional state vector [pod_gpu_norm, pod_cpu_norm, pod_mem_norm]
        """
        # Default maximum capacities (if not provided)
        if max_capacities is None:
            max_capacities = {
                'cpu': 100.0,       # Assume default max CPU is 100 cores
                'memory': 1048576,  # Assume default max memory is 1TB
                'gpu': 8            # Assume default max GPU is 8
            }
        
        # Normalize resource requests
        gpu_request_norm = self.gpu_request / max_capacities['gpu']
        cpu_request_norm = self.cpu_request / max_capacities['cpu'] 
        mem_request_norm = self.memory_request / max_capacities['memory']
        
        return [gpu_request_norm, cpu_request_norm, mem_request_norm]
    
    def is_schedulable(self) -> bool:
        """Check if Pod can be scheduled.
        
        Returns:
            bool: True if Pod can be scheduled, False otherwise
        """
        return self.status == 'Pending'
    
    def __repr__(self) -> str:
        """Return string representation of the Pod."""
        status_str = f"status={self.status}"
        if self.node:
            status_str += f", node={self.node.name}"
        
        return (f"Pod(name={self.name}, "
                f"CPU={self.cpu_request}, "
                f"Memory={self.memory_request}, "
                f"GPU={self.gpu_request}, "
                f"{status_str})")