"""Node class representing compute nodes in a Kubernetes cluster, optimized for simplified scheduler.

Path: simplified_scheduler/entities/node.py
"""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Any

from entities.pod import Pod

class Node:
    """Represents a compute node in a Kubernetes cluster, optimized for simplified scheduler.
    
    Attributes:
        name: Node name
        cpu_capacity: CPU capacity (number of cores)
        memory_capacity: Memory capacity (MB)
        gpu_capacity: Number of GPUs
        labels: Node label dictionary
        cpu_used: Used CPU resources
        memory_used: Used memory resources
        gpu_used: Used GPU resources
        pods: List of Pods currently running on the node
    """
    
    def __init__(self, 
                 name: str, 
                 cpu: float, 
                 memory: int, 
                 gpu: int = 0, 
                 labels: Optional[Dict[str, str]] = None,
                 cpu_used: float = 0,
                 memory_used: int = 0,
                 gpu_used: int = 0):
        """Initialize the node.
        
        Args:
            name: Node name
            cpu: CPU capacity (number of cores)
            memory: Memory capacity (MB)
            gpu: Number of GPUs, default is 0
            labels: Node label dictionary, default is None
            cpu_used: Initial used CPU resources, default is 0
            memory_used: Initial used memory resources, default is 0
            gpu_used: Initial used GPU resources, default is 0
        """
        self.name = name
        self.cpu_capacity = cpu
        self.memory_capacity = memory
        self.gpu_capacity = gpu
        self.labels = labels or {}
        
        # Initialize used resources
        self.cpu_used = cpu_used
        self.memory_used = memory_used
        self.gpu_used = gpu_used
        self.pods = []
    
    def reset(self, cpu_used: float = 0, memory_used: int = 0, gpu_used: int = 0):
        """Reset node state.
        
        Args:
            cpu_used: CPU usage after reset, default is 0
            memory_used: Memory usage after reset, default is 0
            gpu_used: GPU usage after reset, default is 0
        """
        self.cpu_used = cpu_used
        self.memory_used = memory_used
        self.gpu_used = gpu_used
        self.pods = []
    
    @property
    def cpu_free(self) -> float:
        """Get remaining CPU resources."""
        return self.cpu_capacity - self.cpu_used
    
    @property
    def memory_free(self) -> int:
        """Get remaining memory resources."""
        return self.memory_capacity - self.memory_used
    
    @property
    def gpu_free(self) -> int:
        """Get remaining GPU resources."""
        return self.gpu_capacity - self.gpu_used
    
    def can_fit(self, pod: Pod) -> bool:
        """Check if the node can accommodate the specified Pod.
        
        Args:
            pod: Pod object to check
            
        Returns:
            bool: True if the node can accommodate the Pod, False otherwise
        """
        cpu_fit = self.cpu_free >= pod.cpu_request
        mem_fit = self.memory_free >= pod.memory_request
        gpu_fit = self.gpu_free >= pod.gpu_request
        
        return cpu_fit and mem_fit and gpu_fit
    
    def allocate(self, pod: Pod) -> bool:
        """Allocate Pod to the node.
        
        Args:
            pod: Pod object to allocate
            
        Returns:
            bool: True if allocation succeeds, False otherwise
        """
        if not self.can_fit(pod):
            return False
        
        self.cpu_used += pod.cpu_request
        self.memory_used += pod.memory_request
        self.gpu_used += pod.gpu_request
        self.pods.append(pod)
        pod.node = self
        pod.status = 'Running'
        return True
    
    def release(self, pod: Pod) -> bool:
        """Release Pod from the node.
        
        Args:
            pod: Pod object to release
            
        Returns:
            bool: True if release succeeds, False otherwise
        """
        if pod not in self.pods:
            return False
        
        self.cpu_used -= pod.cpu_request
        self.memory_used -= pod.memory_request
        self.gpu_used -= pod.gpu_request
        self.pods.remove(pod)
        pod.node = None
        return True
    
    def get_resource_usage_ratios(self) -> Dict[str, float]:
        """Get usage ratios for various resources.
        
        Returns:
            dict: Dictionary containing CPU, memory and GPU usage ratios
        """
        cpu_ratio = self.cpu_used / self.cpu_capacity if self.cpu_capacity > 0 else 0
        mem_ratio = self.memory_used / self.memory_capacity if self.memory_capacity > 0 else 0
        gpu_ratio = self.gpu_used / self.gpu_capacity if self.gpu_capacity > 0 else 0
        
        return {
            'cpu': cpu_ratio,
            'memory': mem_ratio,
            'gpu': gpu_ratio
        }
    
    def get_resource_usage_vector(self) -> List[float]:
        """Get resource usage ratio vector.
        
        Returns:
            List[float]: [cpu_ratio, mem_ratio, gpu_ratio]
        """
        usage_ratios = self.get_resource_usage_ratios()
        return [usage_ratios['cpu'], usage_ratios['memory'], usage_ratios['gpu']]
    
    def get_resource_free_ratios(self) -> Dict[str, float]:
        """Get remaining ratios for various resources.
        
        Returns:
            dict: Dictionary containing CPU, memory and GPU remaining ratios
        """
        cpu_free_ratio = self.cpu_free / self.cpu_capacity if self.cpu_capacity > 0 else 0
        mem_free_ratio = self.memory_free / self.memory_capacity if self.memory_capacity > 0 else 0
        gpu_free_ratio = self.gpu_free / self.gpu_capacity if self.gpu_capacity > 0 else 0
        
        return {
            'cpu': cpu_free_ratio,
            'memory': mem_free_ratio,
            'gpu': gpu_free_ratio
        }
    
    def get_resource_free_vector(self) -> List[float]:
        """Get resource remaining ratio vector.
        
        Returns:
            List[float]: [cpu_free_ratio, mem_free_ratio, gpu_free_ratio]
        """
        free_ratios = self.get_resource_free_ratios()
        return [free_ratios['cpu'], free_ratios['memory'], free_ratios['gpu']]
    
    def get_resource_imbalance(self) -> float:
        """Calculate resource imbalance (difference between highest and lowest usage ratios).
        
        Returns:
            float: Resource imbalance, range [0,1]
        """
        usage_ratios = self.get_resource_usage_vector()
        
        # If node has no GPU, only consider CPU and memory
        if self.gpu_capacity == 0:
            usage_ratios = usage_ratios[:2]
        
        # If only one resource type, no imbalance
        if len(usage_ratios) <= 1:
            return 0.0
            
        return max(usage_ratios) - min(usage_ratios)
    
    def get_resource_std_dev(self) -> float:
        """Calculate standard deviation of resource usage ratios.
        
        Returns:
            float: Standard deviation of resource usage ratios
        """
        usage_ratios = self.get_resource_usage_vector()
        
        # If node has no GPU, only consider CPU and memory
        if self.gpu_capacity == 0:
            usage_ratios = usage_ratios[:2]
        
        # If only one resource type, standard deviation is 0
        if len(usage_ratios) <= 1:
            return 0.0
            
        return float(np.std(usage_ratios))
    
    def get_state_vector(self, current_pod=None, max_capacities=None, feature_mode='full') -> List[float]:
        """Get vector representation of node state for RL environment.
        
        Args:
            current_pod: Currently considered Pod for scheduling (used to calculate fit features)
            max_capacities: Maximum capacity dictionary in cluster for normalization, format: {'cpu': float, 'memory': int, 'gpu': int}
            feature_mode: Feature mode, 'full' (9-dimensional) or 'simple' (3-dimensional)
            
        Returns:
            List[float]: State vector (3-dimensional or 9-dimensional)
        """
        # Default maximum capacity is current node capacity (if not provided)
        if max_capacities is None:
            max_capacities = {
                'cpu': self.cpu_capacity,
                'memory': self.memory_capacity,
                'gpu': max(self.gpu_capacity, 1)  # Prevent division by zero
            }
        
        if feature_mode == 'simple':
            # Simplified features: only return absolute remaining resources (normalized)
            gpu_free_norm = self.gpu_free / max_capacities['gpu']
            cpu_free_norm = self.cpu_free / max_capacities['cpu']
            mem_free_norm = self.memory_free / max_capacities['memory']
            
            return [gpu_free_norm, cpu_free_norm, mem_free_norm]
        
        else:  # 'full' mode
            # 1-3: Absolute remaining resources (normalized)
            gpu_free_norm = self.gpu_free / max_capacities['gpu']
            cpu_free_norm = self.cpu_free / max_capacities['cpu']
            mem_free_norm = self.memory_free / max_capacities['memory']
            
            # 4-6: Resource remaining ratios
            free_ratios = self.get_resource_free_ratios()
            
            # 7: Schedulability
            can_fit_pod = 1.0 if (current_pod is not None and self.can_fit(current_pod)) else 0.0
            
            # 8-9: Resource balance indicators
            resource_imbalance = self.get_resource_imbalance()
            resource_std_dev = self.get_resource_std_dev()
            
            return [
                gpu_free_norm,
                cpu_free_norm,
                mem_free_norm,
                free_ratios['gpu'],
                free_ratios['cpu'],
                free_ratios['memory'],
                can_fit_pod,
                resource_imbalance,
                resource_std_dev
            ]
    
    def get_available_resources(self) -> Dict[str, Union[float, int]]:
        """Get available resources on the node.
        
        Returns:
            dict: Dictionary containing available CPU, memory and GPU
        """
        return {
            'cpu': self.cpu_free,
            'memory': self.memory_free,
            'gpu': self.gpu_free
        }
    
    def __repr__(self) -> str:
        """Return string representation of the node."""
        return (f"Node(name={self.name}, "
                f"CPU: {self.cpu_used}/{self.cpu_capacity}, "
                f"Memory: {self.memory_used}/{self.memory_capacity}, "
                f"GPU: {self.gpu_used}/{self.gpu_capacity})")