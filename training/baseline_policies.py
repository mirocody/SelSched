# training/baseline_policies.py
"""基线调度策略集合。

Path: simplified_scheduler/training/baseline_policies.py
"""

import numpy as np
from typing import Dict, Any

from entities.node import Node
from entities.utils import filter_nodes_for_pod


class BaselinePolicies:
    """基线调度策略集合类。
    
    该类包含各种基线调度策略的实现，这些策略用于与强化学习模型进行比较。
    """
    
    def __init__(self, env):
        """初始化基线策略。
        
        参数:
            env: K8sSchedulerEnv环境实例
        """
        self.env = env
        # 用于RoundRobin策略的索引
        self._round_robin_index = 0
    
    def random_policy(self, state: Dict[str, np.ndarray]) -> int:
        """随机策略。
        
        参数:
            state: 环境状态
            
        返回:
            int: 选择的动作
        """
        # 从有效动作中随机选择
        valid_actions = np.where(state['action_mask'] == 1)[0]
        return np.random.choice(valid_actions)
    
    def first_fit_policy(self, state: Dict[str, np.ndarray]) -> int:
        """First-Fit策略。
        
        参数:
            state: 环境状态
            
        返回:
            int: 选择的动作
        """
        # 从有效动作中选择第一个（不包括"不调度"选项）
        valid_actions = np.where(state['action_mask'] == 1)[0]
        
        # 排除"不调度"选项
        node_actions = [a for a in valid_actions if a < len(self.env.cluster.nodes)]
        
        if node_actions:
            return node_actions[0]  # 返回第一个有效节点
        else:
            return len(self.env.cluster.nodes)  # 没有有效节点，选择不调度
    
    def binpack_policy(self, state: Dict[str, np.ndarray]) -> int:
        """实现符合K8s标准的BinPack(MostAllocated)策略。
        
        该策略优先选择资源利用率高的节点，类似K8s的MostAllocated插件。
        
        参数:
            state: 环境状态
            
        返回:
            int: 选择的节点索引或"不调度"选项
        """
        # Check if there are Pods to be scheduled
        if self.env.cluster.current_pod_idx >= len(self.env.cluster.current_round_queue):
            return len(self.env.cluster.nodes)  # No Pod to schedule, choose no scheduling
        
        current_pod = self.env.cluster.current_round_queue[self.env.cluster.current_pod_idx]
        suitable_nodes = filter_nodes_for_pod(self.env.cluster.nodes, current_pod)
        
        if not suitable_nodes:
            return len(self.env.cluster.nodes)  # No suitable node, choose no scheduling
        
        # 计算MostAllocated分数 (越高越好)
        def most_allocated_score(node: Node) -> float:
            # K8s的MaxNodeScore是100
            max_score = 100
            
            # 计算各资源的已分配比例
            cpu_score = node.cpu_used / node.cpu_capacity if node.cpu_capacity > 0 else 0
            mem_score = node.memory_used / node.memory_capacity if node.memory_capacity > 0 else 0
            
            # 资源得分
            scores = []
            weights = []
            
            # CPU资源
            scores.append(cpu_score * max_score)
            weights.append(1)
            
            # 内存资源
            scores.append(mem_score * max_score)
            weights.append(1)
            
            # GPU资源 (如果有)
            if node.gpu_capacity > 0:
                gpu_score = node.gpu_used / node.gpu_capacity
                scores.append(gpu_score * max_score)
                weights.append(1)
            
            # 计算加权平均分数
            if sum(weights) == 0:
                return 0
            
            # K8s实现: 所有资源得分的加权平均
            return sum(s * w for s, w in zip(scores, weights)) / sum(weights)
        
        # 选择得分最高的节点
        best_node = max(suitable_nodes, key=most_allocated_score)
        return self.env.cluster.nodes.index(best_node)

    def balanced_allocation_policy(self, state: Dict[str, np.ndarray]) -> int:
        """实现符合K8s标准的BalancedAllocation策略。
        
        该策略尝试选择资源使用率平衡的节点，类似K8s的NodeResourcesBalancedAllocation插件。
        
        参数:
            state: 环境状态
            
        返回:
            int: 选择的节点索引或"不调度"选项
        """
        # Check if there are Pods to be scheduled
        if self.env.cluster.current_pod_idx >= len(self.env.cluster.current_round_queue):
            return len(self.env.cluster.nodes)  # No Pod to schedule, choose no scheduling
        
        current_pod = self.env.cluster.current_round_queue[self.env.cluster.current_pod_idx]
        suitable_nodes = filter_nodes_for_pod(self.env.cluster.nodes, current_pod)
        
        if not suitable_nodes:
            return len(self.env.cluster.nodes)  # No suitable node, choose no scheduling
        
        # 计算BalancedAllocation分数 (越高越好)
        def balanced_allocation_score(node: Node) -> float:
            # K8s的MaxNodeScore是100
            max_score = 100
            
            # 计算各资源的当前使用率和Pod添加后的使用率
            cpu_frac = node.cpu_used / node.cpu_capacity if node.cpu_capacity > 0 else 0
            mem_frac = node.memory_used / node.memory_capacity if node.memory_capacity > 0 else 0
            
            # 计算添加Pod后的使用率
            new_cpu_used = node.cpu_used + current_pod.cpu_request
            new_mem_used = node.memory_used + current_pod.memory_request
            
            new_cpu_frac = new_cpu_used / node.cpu_capacity if node.cpu_capacity > 0 else 0
            new_mem_frac = new_mem_used / node.memory_capacity if node.memory_capacity > 0 else 0
            
            # 资源占用率和权重
            fractions = []
            weights = []
            
            # 添加CPU和内存
            fractions.append(new_cpu_frac)
            weights.append(1)
            fractions.append(new_mem_frac)
            weights.append(1)
            
            # 添加GPU (如果有)
            if node.gpu_capacity > 0:
                gpu_frac = node.gpu_used / node.gpu_capacity
                new_gpu_used = node.gpu_used + current_pod.gpu_request
                new_gpu_frac = new_gpu_used / node.gpu_capacity
                fractions.append(new_gpu_frac)
                weights.append(1)
            
            # 没有资源时返回最大分数
            if sum(weights) == 0:
                return max_score
            
            # 计算方差
            mean = sum(f * w for f, w in zip(fractions, weights)) / sum(weights)
            variance = sum(((f - mean) ** 2) * w for f, w in zip(fractions, weights)) / sum(weights)
            
            # 计算标准差 (K8s源码中使用方差，但标准差更直观)
            std_dev = variance ** 0.5
            
            # 将标准差映射到分数 (标准差越小，分数越高)
            # K8s实现中，方差为0时得分最高(100)，方差为1时得分最低(0)
            return max_score * (1 - std_dev)
        
        # 选择得分最高的节点
        best_node = max(suitable_nodes, key=balanced_allocation_score)
        return self.env.cluster.nodes.index(best_node)

    def capacity_ratio_policy(self, state: Dict[str, np.ndarray]) -> int:
        """实现符合K8s标准的RequestedToCapacityRatio策略。
        
        该策略根据请求与容量比例为节点评分，类似K8s的RequestedToCapacityRatio插件。
        
        参数:
            state: 环境状态
            
        返回:
            int: 选择的节点索引或"不调度"选项
        """
        # Check if there are Pods to be scheduled
        if self.env.cluster.current_pod_idx >= len(self.env.cluster.current_round_queue):
            return len(self.env.cluster.nodes)  # No Pod to schedule, choose no scheduling
        
        current_pod = self.env.cluster.current_round_queue[self.env.cluster.current_pod_idx]
        suitable_nodes = filter_nodes_for_pod(self.env.cluster.nodes, current_pod)
        
        if not suitable_nodes:
            return len(self.env.cluster.nodes)  # No suitable node, choose no scheduling
        
        # K8s的MaxNodeScore是100
        max_score = 100
        
        # 计算RequestedToCapacityRatio分数 (越高越好)
        def capacity_ratio_score(node: Node) -> float:
            # 默认的资源权重 (1:1:1)
            resource_weights = {
                'cpu': 1.0,
                'memory': 1.0,
                'gpu': 1.0
            }
            
            # 计算添加Pod后的请求/容量比
            new_cpu_used = node.cpu_used + current_pod.cpu_request
            new_mem_used = node.memory_used + current_pod.memory_request
            
            cpu_ratio = new_cpu_used / node.cpu_capacity if node.cpu_capacity > 0 else 0
            mem_ratio = new_mem_used / node.memory_capacity if node.memory_capacity > 0 else 0
            
            # 创建分数列表和权重列表
            scores = []
            weights = []
            
            # 添加CPU和内存得分
            scores.append(cpu_ratio)
            weights.append(resource_weights['cpu'])
            
            scores.append(mem_ratio)
            weights.append(resource_weights['memory'])
            
            # 添加GPU得分 (如果有)
            if node.gpu_capacity > 0:
                new_gpu_used = node.gpu_used + current_pod.gpu_request
                gpu_ratio = new_gpu_used / node.gpu_capacity
                scores.append(gpu_ratio)
                weights.append(resource_weights['gpu'])
            
            # 计算加权函数分数
            # 在K8s中，使用传递到插件的函数映射分数，这里我们使用线性映射作为默认
            # 线性映射: f(x) = x * 100，适合资源装箱
            mapped_scores = [s * max_score for s in scores]
            
            # 如果没有权重，返回0
            if sum(weights) == 0:
                return 0
            
            # 计算加权平均分数
            return sum(s * w for s, w in zip(mapped_scores, weights)) / sum(weights)
        
        # 选择得分最高的节点
        best_node = max(suitable_nodes, key=capacity_ratio_score)
        return self.env.cluster.nodes.index(best_node)

    def least_requested_policy(self, state: Dict[str, np.ndarray]) -> int:
        """K8s LeastRequested策略 - 选择资源使用率最低的节点。
        
        与BinPack相反，倾向于将负载分散到集群中。
        
        参数:
            state: 环境状态
            
        返回:
            int: 选择的节点索引或"不调度"选项
        """
        # Check if there are Pods to be scheduled
        if self.env.cluster.current_pod_idx >= len(self.env.cluster.current_round_queue):
            return len(self.env.cluster.nodes)
        
        current_pod = self.env.cluster.current_round_queue[self.env.cluster.current_pod_idx]
        suitable_nodes = filter_nodes_for_pod(self.env.cluster.nodes, current_pod)
        
        if not suitable_nodes:
            return len(self.env.cluster.nodes)
        
        def least_requested_score(node: Node) -> float:
            """计算LeastRequested分数 - 分数越高表示资源越空闲"""
            max_score = 100
            
            # 计算剩余资源比例
            cpu_free = (node.cpu_capacity - node.cpu_used) / node.cpu_capacity if node.cpu_capacity > 0 else 0
            mem_free = (node.memory_capacity - node.memory_used) / node.memory_capacity if node.memory_capacity > 0 else 0
            
            scores = []
            weights = []
            
            # CPU资源
            scores.append(cpu_free * max_score)
            weights.append(1)
            
            # 内存资源
            scores.append(mem_free * max_score)
            weights.append(1)
            
            # GPU资源 (如果有)
            if node.gpu_capacity > 0:
                gpu_free = (node.gpu_capacity - node.gpu_used) / node.gpu_capacity
                scores.append(gpu_free * max_score)
                weights.append(1)
            
            # 计算加权平均分数
            if sum(weights) == 0:
                return 0
                
            return sum(s * w for s, w in zip(scores, weights)) / sum(weights)
        
        # 选择得分最高（最空闲）的节点
        best_node = max(suitable_nodes, key=least_requested_score)
        return self.env.cluster.nodes.index(best_node)

    def round_robin_policy(self, state: Dict[str, np.ndarray]) -> int:
        """轮询策略 - 依次选择下一个可用节点。
        
        确保负载均匀分布在所有节点上。
        
        参数:
            state: 环境状态
            
        返回:
            int: 选择的节点索引或"不调度"选项
        """
        # Check if there are Pods to be scheduled
        if self.env.cluster.current_pod_idx >= len(self.env.cluster.current_round_queue):
            return len(self.env.cluster.nodes)
        
        current_pod = self.env.cluster.current_round_queue[self.env.cluster.current_pod_idx]
        
        # 从上次的位置开始查找
        start_index = self._round_robin_index
        for i in range(len(self.env.cluster.nodes)):
            node_idx = (start_index + i) % len(self.env.cluster.nodes)
            node = self.env.cluster.nodes[node_idx]
            
            if node.can_fit(current_pod):
                # 更新轮询索引为下一个节点
                self._round_robin_index = (node_idx + 1) % len(self.env.cluster.nodes)
                return node_idx
        
        # 没有找到合适的节点
        return len(self.env.cluster.nodes)

    def best_fit_policy(self, state: Dict[str, np.ndarray]) -> int:
        """BestFit策略 - 选择剩余资源最接近需求的节点，减少碎片。
        
        这个策略试图找到"最合适"的节点，即资源剩余量刚好够用，
        从而减少资源碎片化。
        
        参数:
            state: 环境状态
            
        返回:
            int: 选择的节点索引或"不调度"选项
        """
        # Check if there are Pods to be scheduled
        if self.env.cluster.current_pod_idx >= len(self.env.cluster.current_round_queue):
            return len(self.env.cluster.nodes)
        
        current_pod = self.env.cluster.current_round_queue[self.env.cluster.current_pod_idx]
        suitable_nodes = filter_nodes_for_pod(self.env.cluster.nodes, current_pod)
        
        if not suitable_nodes:
            return len(self.env.cluster.nodes)
        
        def best_fit_score(node: Node) -> float:
            """计算BestFit分数 - 资源浪费越少分数越高"""
            # 计算剩余资源与需求的差距（归一化）
            waste_scores = []
            
            # CPU浪费
            cpu_waste = (node.cpu_free - current_pod.cpu_request) / node.cpu_capacity
            waste_scores.append(cpu_waste)
            
            # 内存浪费
            mem_waste = (node.memory_free - current_pod.memory_request) / node.memory_capacity
            waste_scores.append(mem_waste)
            
            # GPU浪费（如果Pod需要GPU）
            if current_pod.gpu_request > 0 and node.gpu_capacity > 0:
                gpu_waste = (node.gpu_free - current_pod.gpu_request) / node.gpu_capacity
                waste_scores.append(gpu_waste)
            
            # 计算平均浪费（越小越好，所以返回负值）
            avg_waste = sum(waste_scores) / len(waste_scores)
            
            # 如果资源刚好够用（浪费接近0），给予额外奖励
            if avg_waste < 0.1:  # 浪费小于10%
                return -avg_waste + 10  # 额外加分
            else:
                return -avg_waste
        
        # 选择得分最高（浪费最少）的节点
        best_node = max(suitable_nodes, key=best_fit_score)
        return self.env.cluster.nodes.index(best_node)

    def get_all_policies(self) -> Dict[str, Any]:
        """Get all baseline policies.
        
        Returns:
            Dict[str, Any]: Mapping from policy names to policy functions
        """
        return {
            'Random': self.random_policy,
            'RoundRobin': self.round_robin_policy,
            # 'FirstFit': self.first_fit_policy,
            'BinPack': self.binpack_policy,
            'Balanced': self.balanced_allocation_policy,
            # 'CapacityRatio': self.capacity_ratio_policy,
            # 'LeastRequested': self.least_requested_policy,
            # 'BestFit': self.best_fit_policy
        }