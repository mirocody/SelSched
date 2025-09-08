"""Entity-related utility functions, optimized for simplified scheduler.

Path: simplified_scheduler/entities/utils.py
"""

from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
from entities.node import Node
from entities.pod import Pod


def get_cluster_capacities(nodes: List[Node]) -> Dict[str, Union[float, int]]:
    """Get maximum resource capacities of all nodes in the cluster.
    
    Args:
        nodes: List of nodes
        
    Returns:
        Dict: Dictionary containing maximum CPU, memory and GPU capacities
    """
    if not nodes:
        return {'cpu': 1.0, 'memory': 1, 'gpu': 1}
    
    return {
        'cpu': max(node.cpu_capacity for node in nodes),
        'memory': max(node.memory_capacity for node in nodes),
        'gpu': max(node.gpu_capacity for node in nodes) if any(node.gpu_capacity > 0 for node in nodes) else 1
    }


def calculate_cluster_resource_usage(nodes: List[Node]) -> Dict[str, float]:
    """Calculate overall resource usage rates for the cluster.
    
    Args:
        nodes: List of nodes
        
    Returns:
        dict: Dictionary containing CPU, memory and GPU usage rates
    """
    if not nodes:
        return {'cpu': 0.0, 'memory': 0.0, 'gpu': 0.0}
    
    total_cpu_capacity = sum(node.cpu_capacity for node in nodes)
    total_memory_capacity = sum(node.memory_capacity for node in nodes)
    total_gpu_capacity = sum(node.gpu_capacity for node in nodes)
    
    total_cpu_used = sum(node.cpu_used for node in nodes)
    total_memory_used = sum(node.memory_used for node in nodes)
    total_gpu_used = sum(node.gpu_used for node in nodes)
    
    cpu_utilization = total_cpu_used / total_cpu_capacity if total_cpu_capacity > 0 else 0
    memory_utilization = total_memory_used / total_memory_capacity if total_memory_capacity > 0 else 0
    gpu_utilization = total_gpu_used / total_gpu_capacity if total_gpu_capacity > 0 else 0
    
    return {
        'cpu': cpu_utilization,
        'memory': memory_utilization,
        'gpu': gpu_utilization
    }


def calculate_gpu_allocation_rate(nodes: List[Node]) -> float:
    """Calculate GPU allocation rate (main optimization target).
    
    Args:
        nodes: List of nodes
        
    Returns:
        float: GPU allocation rate, range [0,1]
    """
    total_gpu_capacity = sum(node.gpu_capacity for node in nodes)
    total_gpu_used = sum(node.gpu_used for node in nodes)
    
    return total_gpu_used / total_gpu_capacity if total_gpu_capacity > 0 else 0


def calculate_resource_imbalance(nodes: List[Node]) -> float:
    """Calculate cluster-level resource imbalance.
    
    Resource imbalance is defined as the usage rate differences between different
    resource dimensions (CPU, memory, GPU) in the cluster.
    
    Args:
        nodes: List of nodes
        
    Returns:
        float: Cluster resource imbalance, range [0,1]
    """
    usage = calculate_cluster_resource_usage(nodes)
    
    # Get usage rate list
    usage_values = [usage['cpu'], usage['memory']]
    
    # Only consider GPU usage rate when GPU capacity is greater than 0
    total_gpu_capacity = sum(node.gpu_capacity for node in nodes)
    if total_gpu_capacity > 0:
        usage_values.append(usage['gpu'])
    
    # Calculate maximum usage rate difference
    if not usage_values:
        return 0.0
    
    return max(usage_values) - min(usage_values)


def filter_nodes_for_pod(nodes: List[Node], pod: Pod) -> List[Node]:
    """Filter nodes that can accommodate the specified Pod.
    
    Args:
        nodes: List of nodes
        pod: Pod to be scheduled
        
    Returns:
        List[Node]: List of nodes that can accommodate the Pod
    """
    return [node for node in nodes if node.can_fit(pod)]


def get_best_fit_node(nodes: List[Node], pod: Pod) -> Optional[Node]:
    """Select the best node for Pod using Best-Fit strategy.
    
    Best-Fit strategy selects the node with minimum resource surplus that can still
    accommodate the Pod, to maximize resource utilization.
    
    Args:
        nodes: List of nodes
        pod: Pod to be scheduled
        
    Returns:
        Optional[Node]: Best node, None if none available
    """
    suitable_nodes = filter_nodes_for_pod(nodes, pod)
    
    if not suitable_nodes:
        return None
    
    # For GPU-intensive Pods, prioritize GPU resources
    if pod.gpu_request > 0:
        gpu_nodes = [n for n in suitable_nodes if n.gpu_capacity > 0]
        if gpu_nodes:
            # Select the most tightly matched GPU node (least remaining GPU)
            return min(gpu_nodes, key=lambda n: n.gpu_free if n.gpu_free >= pod.gpu_request else float('inf'))
    
    # Calculate resource surplus score for each node (lower is better)
    def fit_score(node: Node) -> float:
        # Normalize remaining resources (considering various resource dimensions)
        cpu_norm = node.cpu_free / node.cpu_capacity if node.cpu_capacity > 0 else 1
        mem_norm = node.memory_free / node.memory_capacity if node.memory_capacity > 0 else 1
        
        # Comprehensive score (weights can be adjusted based on actual needs)
        if pod.gpu_request > 0 and node.gpu_capacity > 0:
            gpu_norm = node.gpu_free / node.gpu_capacity
            return 0.5 * gpu_norm + 0.3 * cpu_norm + 0.2 * mem_norm
        else:
            return 0.6 * cpu_norm + 0.4 * mem_norm
    
    return min(suitable_nodes, key=fit_score)


def get_node_states(nodes: List[Node], current_pod: Optional[Pod] = None, 
                   feature_mode: str = 'full') -> List[List[float]]:
    """Get state vectors for all nodes.
    
    Args:
        nodes: List of nodes
        current_pod: Current Pod, used to calculate can_fit feature
        feature_mode: Feature mode, 'full' or 'simple'
        
    Returns:
        List[List[float]]: List of node state vectors
    """
    # Get cluster maximum capacity for normalization
    max_capacities = get_cluster_capacities(nodes)
    
    states = []
    for node in nodes:
        state = node.get_state_vector(current_pod, max_capacities, feature_mode)
        states.append(state)
    
    return states


def get_pod_state(pod: Pod, nodes: List[Node]) -> List[float]:
    """Get state vector representation of Pod.
    
    Args:
        pod: Pod object
        nodes: List of nodes (used to get cluster maximum capacity)
        
    Returns:
        List[float]: 3-dimensional state vector of Pod
    """
    max_capacities = get_cluster_capacities(nodes)
    
    return pod.get_state_vector(max_capacities)