"""Pod类，表示Kubernetes中的Pod，为简化版调度器优化。

Path: simplified_scheduler/entities/pod.py
"""

from typing import Optional, Dict, List, Union, Any


class Pod:
    """Kubernetes中的Pod表示，针对简化版调度器优化。
    
    属性:
        name: Pod名称
        cpu_request: CPU请求（核心数）
        memory_request: 内存请求（MB）
        gpu_request: GPU请求数量
        priority: 优先级
        namespace: 命名空间
        node: 分配的节点
        status: Pod状态
    """
    
    def __init__(self, 
                 name: str, 
                 cpu_request: float, 
                 memory_request: int, 
                 gpu_request: int = 0, 
                 priority: int = 0, 
                 namespace: str = 'default'):
        """初始化Pod。
        
        参数:
            name: Pod名称
            cpu_request: CPU请求（核心数）
            memory_request: 内存请求（MB）
            gpu_request: GPU请求数量，默认为0
            priority: 优先级，默认为0
            namespace: 命名空间，默认为'default'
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
        """获取Pod的资源请求。
        
        返回:
            dict: 包含CPU、内存和GPU请求的字典
        """
        return {
            'cpu': self.cpu_request,
            'memory': self.memory_request,
            'gpu': self.gpu_request
        }
    
    def get_state_vector(self, max_capacities=None) -> List[float]:
        """获取Pod状态的3维向量表示，用于RL环境。
        
        参数:
            max_capacities: 集群中最大容量字典，用于归一化，格式为{'cpu': float, 'memory': int, 'gpu': int}
            
        返回:
            List[float]: 3维状态向量 [pod_gpu_norm, pod_cpu_norm, pod_mem_norm]
        """
        # 默认最大容量（如果未提供）
        if max_capacities is None:
            max_capacities = {
                'cpu': 100.0,       # 假设默认最大CPU为100核
                'memory': 1048576,  # 假设默认最大内存为1TB
                'gpu': 8            # 假设默认最大GPU为8
            }
        
        # 归一化资源需求
        gpu_request_norm = self.gpu_request / max_capacities['gpu']
        cpu_request_norm = self.cpu_request / max_capacities['cpu'] 
        mem_request_norm = self.memory_request / max_capacities['memory']
        
        return [gpu_request_norm, cpu_request_norm, mem_request_norm]
    
    def is_schedulable(self) -> bool:
        """检查Pod是否可以被调度。
        
        返回:
            bool: 如果Pod可以被调度则返回True，否则返回False
        """
        return self.status == 'Pending'
    
    def __repr__(self) -> str:
        """返回Pod的字符串表示。"""
        status_str = f"status={self.status}"
        if self.node:
            status_str += f", node={self.node.name}"
        
        return (f"Pod(name={self.name}, "
                f"CPU={self.cpu_request}, "
                f"Memory={self.memory_request}, "
                f"GPU={self.gpu_request}, "
                f"{status_str})")