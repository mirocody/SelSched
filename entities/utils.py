"""实体相关工具函数，为简化版调度器优化。

Path: simplified_scheduler/entities/utils.py
"""

from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
from entities.node import Node
from entities.pod import Pod


def get_cluster_capacities(nodes: List[Node]) -> Dict[str, Union[float, int]]:
    """获取集群中所有节点的最大资源容量。
    
    参数:
        nodes: 节点列表
        
    返回:
        Dict: 包含最大CPU、内存和GPU容量的字典
    """
    if not nodes:
        return {'cpu': 1.0, 'memory': 1, 'gpu': 1}
    
    return {
        'cpu': max(node.cpu_capacity for node in nodes),
        'memory': max(node.memory_capacity for node in nodes),
        'gpu': max(node.gpu_capacity for node in nodes) if any(node.gpu_capacity > 0 for node in nodes) else 1
    }


def calculate_cluster_resource_usage(nodes: List[Node]) -> Dict[str, float]:
    """计算集群整体的资源使用率。
    
    参数:
        nodes: 节点列表
        
    返回:
        dict: 包含CPU、内存和GPU使用率的字典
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
    """计算GPU分配率（主要优化目标）。
    
    参数:
        nodes: 节点列表
        
    返回:
        float: GPU分配率，范围[0,1]
    """
    total_gpu_capacity = sum(node.gpu_capacity for node in nodes)
    total_gpu_used = sum(node.gpu_used for node in nodes)
    
    return total_gpu_used / total_gpu_capacity if total_gpu_capacity > 0 else 0


def calculate_resource_imbalance(nodes: List[Node]) -> float:
    """计算集群级别的资源不平衡度。
    
    资源不平衡度定义为集群中不同资源维度（CPU、内存、GPU）的使用率差异。
    
    参数:
        nodes: 节点列表
        
    返回:
        float: 集群资源不平衡度，范围[0,1]
    """
    usage = calculate_cluster_resource_usage(nodes)
    
    # 获取使用率列表
    usage_values = [usage['cpu'], usage['memory']]
    
    # 只有当GPU容量大于0时，才考虑GPU使用率
    total_gpu_capacity = sum(node.gpu_capacity for node in nodes)
    if total_gpu_capacity > 0:
        usage_values.append(usage['gpu'])
    
    # 计算最大使用率差异
    if not usage_values:
        return 0.0
    
    return max(usage_values) - min(usage_values)


def filter_nodes_for_pod(nodes: List[Node], pod: Pod) -> List[Node]:
    """筛选能够容纳指定Pod的节点。
    
    参数:
        nodes: 节点列表
        pod: 要调度的Pod
        
    返回:
        List[Node]: 可以容纳Pod的节点列表
    """
    return [node for node in nodes if node.can_fit(pod)]


def get_best_fit_node(nodes: List[Node], pod: Pod) -> Optional[Node]:
    """使用Best-Fit策略为Pod选择最佳节点。
    
    Best-Fit策略会选择资源余量最小但仍能容纳Pod的节点，以最大化资源利用率。
    
    参数:
        nodes: 节点列表
        pod: 要调度的Pod
        
    返回:
        Optional[Node]: 最佳节点，如果没有则返回None
    """
    suitable_nodes = filter_nodes_for_pod(nodes, pod)
    
    if not suitable_nodes:
        return None
    
    # 对于GPU密集型Pod，优先考虑GPU资源
    if pod.gpu_request > 0:
        gpu_nodes = [n for n in suitable_nodes if n.gpu_capacity > 0]
        if gpu_nodes:
            # 选择最紧密配合的GPU节点（剩余GPU最少）
            return min(gpu_nodes, key=lambda n: n.gpu_free if n.gpu_free >= pod.gpu_request else float('inf'))
    
    # 计算每个节点的资源余量分数（越低越好）
    def fit_score(node: Node) -> float:
        # 归一化剩余资源（考虑各种资源维度）
        cpu_norm = node.cpu_free / node.cpu_capacity if node.cpu_capacity > 0 else 1
        mem_norm = node.memory_free / node.memory_capacity if node.memory_capacity > 0 else 1
        
        # 综合得分（权重可根据实际需求调整）
        if pod.gpu_request > 0 and node.gpu_capacity > 0:
            gpu_norm = node.gpu_free / node.gpu_capacity
            return 0.5 * gpu_norm + 0.3 * cpu_norm + 0.2 * mem_norm
        else:
            return 0.6 * cpu_norm + 0.4 * mem_norm
    
    return min(suitable_nodes, key=fit_score)


def get_node_states(nodes: List[Node], current_pod: Optional[Pod] = None, 
                   feature_mode: str = 'full') -> List[List[float]]:
    """获取所有节点的状态向量。
    
    参数:
        nodes: 节点列表
        current_pod: 当前Pod，用于计算can_fit特征
        feature_mode: 特征模式，'full'或'simple'
        
    返回:
        List[List[float]]: 节点状态向量列表
    """
    # 获取集群最大容量用于归一化
    max_capacities = get_cluster_capacities(nodes)
    
    states = []
    for node in nodes:
        state = node.get_state_vector(current_pod, max_capacities, feature_mode)
        states.append(state)
    
    return states


def get_pod_state(pod: Pod, nodes: List[Node]) -> List[float]:
    """获取Pod的状态向量表示。
    
    参数:
        pod: Pod对象
        nodes: 节点列表（用于获取集群最大容量）
        
    返回:
        List[float]: Pod的3维状态向量
    """
    max_capacities = get_cluster_capacities(nodes)
    
    return pod.get_state_vector(max_capacities)