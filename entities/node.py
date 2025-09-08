"""节点类，表示Kubernetes集群中的计算节点，为简化版调度器优化。

Path: simplified_scheduler/entities/node.py
"""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Any

from entities.pod import Pod

class Node:
    """Kubernetes集群中的计算节点表示，针对简化版调度器优化。
    
    属性:
        name: 节点名称
        cpu_capacity: CPU容量（核心数）
        memory_capacity: 内存容量（MB）
        gpu_capacity: GPU数量
        labels: 节点标签字典
        cpu_used: 已使用的CPU资源
        memory_used: 已使用的内存资源
        gpu_used: 已使用的GPU资源
        pods: 当前运行在节点上的Pod列表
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
        """初始化节点。
        
        参数:
            name: 节点名称
            cpu: CPU容量（核心数）
            memory: 内存容量（MB）
            gpu: GPU数量，默认为0
            labels: 节点标签字典，默认为None
            cpu_used: 初始已使用CPU资源，默认为0
            memory_used: 初始已使用内存资源，默认为0
            gpu_used: 初始已使用GPU资源，默认为0
        """
        self.name = name
        self.cpu_capacity = cpu
        self.memory_capacity = memory
        self.gpu_capacity = gpu
        self.labels = labels or {}
        
        # 初始化已使用资源
        self.cpu_used = cpu_used
        self.memory_used = memory_used
        self.gpu_used = gpu_used
        self.pods = []
    
    def reset(self, cpu_used: float = 0, memory_used: int = 0, gpu_used: int = 0):
        """重置节点状态。
        
        参数:
            cpu_used: 重置后的CPU已用量，默认为0
            memory_used: 重置后的内存已用量，默认为0
            gpu_used: 重置后的GPU已用量，默认为0
        """
        self.cpu_used = cpu_used
        self.memory_used = memory_used
        self.gpu_used = gpu_used
        self.pods = []
    
    @property
    def cpu_free(self) -> float:
        """获取剩余CPU资源。"""
        return self.cpu_capacity - self.cpu_used
    
    @property
    def memory_free(self) -> int:
        """获取剩余内存资源。"""
        return self.memory_capacity - self.memory_used
    
    @property
    def gpu_free(self) -> int:
        """获取剩余GPU资源。"""
        return self.gpu_capacity - self.gpu_used
    
    def can_fit(self, pod: Pod) -> bool:
        """检查节点是否能容纳指定的Pod。
        
        参数:
            pod: 要检查的Pod对象
            
        返回:
            bool: 如果节点可以容纳该Pod则返回True，否则返回False
        """
        cpu_fit = self.cpu_free >= pod.cpu_request
        mem_fit = self.memory_free >= pod.memory_request
        gpu_fit = self.gpu_free >= pod.gpu_request
        
        return cpu_fit and mem_fit and gpu_fit
    
    def allocate(self, pod: Pod) -> bool:
        """将Pod分配到节点上。
        
        参数:
            pod: 要分配的Pod对象
            
        返回:
            bool: 如果分配成功则返回True，否则返回False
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
        """从节点上释放Pod。
        
        参数:
            pod: 要释放的Pod对象
            
        返回:
            bool: 如果释放成功则返回True，否则返回False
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
        """获取各类资源的使用率。
        
        返回:
            dict: 包含CPU、内存和GPU使用率的字典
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
        """获取资源使用率向量。
        
        返回:
            List[float]: [cpu_ratio, mem_ratio, gpu_ratio]
        """
        usage_ratios = self.get_resource_usage_ratios()
        return [usage_ratios['cpu'], usage_ratios['memory'], usage_ratios['gpu']]
    
    def get_resource_free_ratios(self) -> Dict[str, float]:
        """获取各类资源的剩余比例。
        
        返回:
            dict: 包含CPU、内存和GPU剩余比例的字典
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
        """获取资源剩余比例向量。
        
        返回:
            List[float]: [cpu_free_ratio, mem_free_ratio, gpu_free_ratio]
        """
        free_ratios = self.get_resource_free_ratios()
        return [free_ratios['cpu'], free_ratios['memory'], free_ratios['gpu']]
    
    def get_resource_imbalance(self) -> float:
        """计算资源不平衡度（最高与最低使用率之差）。
        
        返回:
            float: 资源不平衡度，范围[0,1]
        """
        usage_ratios = self.get_resource_usage_vector()
        
        # 如果节点没有GPU，只考虑CPU和内存
        if self.gpu_capacity == 0:
            usage_ratios = usage_ratios[:2]
        
        # 如果只有一种资源，没有不平衡
        if len(usage_ratios) <= 1:
            return 0.0
            
        return max(usage_ratios) - min(usage_ratios)
    
    def get_resource_std_dev(self) -> float:
        """计算资源使用率的标准差。
        
        返回:
            float: 资源使用率标准差
        """
        usage_ratios = self.get_resource_usage_vector()
        
        # 如果节点没有GPU，只考虑CPU和内存
        if self.gpu_capacity == 0:
            usage_ratios = usage_ratios[:2]
        
        # 如果只有一种资源，标准差为0
        if len(usage_ratios) <= 1:
            return 0.0
            
        return float(np.std(usage_ratios))
    
    def get_state_vector(self, current_pod=None, max_capacities=None, feature_mode='full') -> List[float]:
        """获取节点状态的向量表示，用于RL环境。
        
        参数:
            current_pod: 当前正在考虑调度的Pod（用于计算fit特征）
            max_capacities: 集群中最大容量字典，用于归一化，格式为{'cpu': float, 'memory': int, 'gpu': int}
            feature_mode: 特征模式，'full'（9维）或'simple'（3维）
            
        返回:
            List[float]: 状态向量（3维或9维）
        """
        # 默认最大容量为当前节点容量（如果未提供）
        if max_capacities is None:
            max_capacities = {
                'cpu': self.cpu_capacity,
                'memory': self.memory_capacity,
                'gpu': max(self.gpu_capacity, 1)  # 防止除以零
            }
        
        if feature_mode == 'simple':
            # 简化特征：只返回绝对资源剩余量（归一化）
            gpu_free_norm = self.gpu_free / max_capacities['gpu']
            cpu_free_norm = self.cpu_free / max_capacities['cpu']
            mem_free_norm = self.memory_free / max_capacities['memory']
            
            return [gpu_free_norm, cpu_free_norm, mem_free_norm]
        
        else:  # 'full'模式
            # 1-3: 绝对资源剩余量（归一化）
            gpu_free_norm = self.gpu_free / max_capacities['gpu']
            cpu_free_norm = self.cpu_free / max_capacities['cpu']
            mem_free_norm = self.memory_free / max_capacities['memory']
            
            # 4-6: 资源剩余比例
            free_ratios = self.get_resource_free_ratios()
            
            # 7: 可调度性
            can_fit_pod = 1.0 if (current_pod is not None and self.can_fit(current_pod)) else 0.0
            
            # 8-9: 资源平衡指标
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
        """获取节点上可用的资源。
        
        返回:
            dict: 包含可用CPU、内存和GPU的字典
        """
        return {
            'cpu': self.cpu_free,
            'memory': self.memory_free,
            'gpu': self.gpu_free
        }
    
    def __repr__(self) -> str:
        """返回节点的字符串表示。"""
        return (f"Node(name={self.name}, "
                f"CPU: {self.cpu_used}/{self.cpu_capacity}, "
                f"Memory: {self.memory_used}/{self.memory_capacity}, "
                f"GPU: {self.gpu_used}/{self.gpu_capacity})")