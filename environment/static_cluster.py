# environment/static_cluster.py
"""静态集群模拟器，管理节点和Pod资源分配，支持轮询式调度。
添加了最大轮次限制以支持消融实验。

Path: simplified_scheduler/environment/static_cluster.py
"""

from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
from copy import deepcopy
import random
import logging

from entities.node import Node
from entities.pod import Pod
from entities.utils import (
    calculate_gpu_allocation_rate,
    get_cluster_capacities,
    get_node_states,
    get_pod_state
)

from environment.pod_generator import PodGenerator

# 添加日志器
logger = logging.getLogger("StaticCluster")

class StaticCluster:
    """静态集群模拟器，管理节点和Pod的资源分配。
    
    该类实现了一个K8s式的调度模拟器，支持轮询调度机制。
    在每个episode开始时生成所有Pod和节点，然后进行静态调度决策。
    对于未调度的Pod，会在下一轮继续尝试，直到所有Pod都无法被调度为止。
    
    属性:
        nodes: 集群节点列表
        pods: 待调度的Pod列表
        scheduled_pods: 已调度的Pod列表
        current_round_queue: 当前轮次待调度的Pod队列
        next_round_queue: 下一轮次待调度的Pod队列
        current_pod_idx: 当前轮次队列中的索引
        max_capacities: 集群最大资源容量
        round_count: 当前调度轮次
        max_rounds: 最大允许调度轮次（新增）
        max_ineffective_rounds: 最大连续无效轮次
        round_penalty: 轮次惩罚系数，用于惩罚过多轮次
    """
    
    def __init__(self, config: Dict[str, Any]):
        """初始化静态集群。"""
        self.config = config  # 保存配置，以便在reset中使用
        self.nodes = []
        self.pods = []
        self.scheduled_pods = []
        self.current_round_queue = [] # 当前轮次队列
        self.next_round_queue = []    # 下一轮次队列
        self.current_pod_idx = 0
        self.max_capacities = {}
        self.round_count = 0  # 调度轮次计数
        
        # 新增：最大轮次限制（用于消融实验）
        env_params = config.get('environment_params', {})
        self.max_rounds = env_params.get('max_rounds', float('inf'))  # 默认无限制
        self.node_feature_mode = env_params.get('node_feature_mode', 'full')
        
        # 检查是否启用skip action
        self.enable_skip_action = config.get('enable_skip_action', True)

        # 连续无效轮次限制和惩罚系数
        self.max_ineffective_rounds = env_params.get('max_ineffective_rounds', 3)
        self.round_penalty = env_params.get('round_penalty', 100.0)
        self.consecutive_ineffective_rounds = 0  # 连续无效轮次计数
        self.round_scheduled_count = 0  # 当前轮次已调度Pod数
        
        # 记录调度轮次信息
        logger.info(f"初始化集群，设置最大轮次: {self.max_rounds}, 最大连续无效轮次: {self.max_ineffective_rounds}, 轮次惩罚: {self.round_penalty}")
        
        # 创建节点
        self._create_nodes(config)
        
        # 创建Pod
        if config.get('pod_generation', {}).get('enabled', False):
            # 使用Pod生成器
            pod_generator = PodGenerator(config)
            pod_configs = pod_generator.generate_pods()
            self._create_pods_from_configs(pod_configs)
        else:
            # 使用预定义的Pod配置
            self._create_pods(config)

        # 保存初始pod配置，用于每次reset时重建pods
        self.initial_pod_configs = []
        for pod in self.pods:
            self.initial_pod_configs.append({
                'name': pod.name,
                'cpu_request': pod.cpu_request,
                'memory_request': pod.memory_request,
                'gpu_request': pod.gpu_request
            })     

        # 更新最大容量
        self.max_capacities = get_cluster_capacities(self.nodes)
    
    def _create_nodes(self, config: Dict[str, Any]):
        """根据配置创建节点。
        
        参数:
            config: 集群配置
        """
        node_configs = config.get('nodes', [])
        for i, node_config in enumerate(node_configs):
            node_name = node_config.get('name', f"node-{i}")
            cpu = node_config.get('cpu', 1)
            memory = node_config.get('memory', 1024)
            gpu = node_config.get('gpu', 0)
            
            # 获取节点初始资源使用情况（如果有）
            cpu_used = node_config.get('cpu_used', 0)
            memory_used = node_config.get('memory_used', 0)
            gpu_used = node_config.get('gpu_used', 0)
            
            node = Node(
                name=node_name,
                cpu=cpu,
                memory=memory,
                gpu=gpu,
                cpu_used=cpu_used,
                memory_used=memory_used,
                gpu_used=gpu_used
            )
            self.nodes.append(node)
    
    def _create_pods(self, config: Dict[str, Any]):
        """根据配置创建待调度的Pod。
        
        参数:
            config: 集群配置
        """
        pod_configs = config.get('pods', [])
        for i, pod_config in enumerate(pod_configs):
            pod_name = pod_config.get('name', f"pod-{i}")
            cpu_request = pod_config.get('cpu_request', 0.1)
            memory_request = pod_config.get('memory_request', 128)
            gpu_request = pod_config.get('gpu_request', 0)
            
            pod = Pod(
                name=pod_name,
                cpu_request=cpu_request,
                memory_request=memory_request,
                gpu_request=gpu_request
            )
            self.pods.append(pod)

    def _create_pods_from_configs(self, pod_configs: List[Dict[str, Any]]):
        """根据Pod配置列表创建Pod。
        
        参数:
            pod_configs: Pod配置列表
        """
        for pod_config in pod_configs:
            pod_name = pod_config.get('name', f"pod-{len(self.pods)}")
            cpu_request = pod_config.get('cpu_request', 0.1)
            memory_request = pod_config.get('memory_request', 128)
            gpu_request = pod_config.get('gpu_request', 0)
            
            pod = Pod(
                name=pod_name,
                cpu_request=cpu_request,
                memory_request=memory_request,
                gpu_request=gpu_request
            )
            self.pods.append(pod)

    def reset(self, seed=None):
        """重置集群状态。
        
        参数:
            seed: 随机种子，如果提供则用于打乱pod顺序
        """
        # 重置调度轮次和连续无效轮次计数
        self.round_count = 0
        self.consecutive_ineffective_rounds = 0
        self.round_scheduled_count = 0
        
        # 重置Skip action统计
        self.strategic_skip_count = 0  # 策略性跳过次数（有节点可用但选择跳过）
        self.forced_skip_count = 0  # 被迫跳过次数（没有节点可用）
        self.total_skip_count = 0  # 总跳过次数
        
        # 处理节点重置
        node_configs = self.config.get('nodes', [])
        for i, node in enumerate(self.nodes):
            # 如果配置中有初始资源使用情况，则使用配置值
            if i < len(node_configs):
                node_config = node_configs[i]
                cpu_used = node_config.get('cpu_used', 0)
                memory_used = node_config.get('memory_used', 0)
                gpu_used = node_config.get('gpu_used', 0)
                node.reset(cpu_used, memory_used, gpu_used)
            else:
                # 否则完全重置
                node.reset()
        
        # 检查是否需要重新生成Pod
        regenerate_pods = self.config.get('pod_generation', {}).get('regenerate_each_episode', False)
        
        if self.config.get('pod_generation', {}).get('enabled', False) and regenerate_pods:
            # 清空现有Pod
            self.pods = []
            self.scheduled_pods = []
            
            # 重新生成Pod
            pod_generator = PodGenerator(self.config)
            pod_configs = pod_generator.generate_pods()
            self._create_pods_from_configs(pod_configs)
            
            # 更新最大容量（如果Pod资源发生显著变化）
            self.max_capacities = get_cluster_capacities(self.nodes)
        else:
            # 重新创建pods，确保每次都从相同的初始状态开始
            self.pods = []
            self.scheduled_pods = []
            
            # 从保存的初始配置重新创建pods
            for pod_config in self.initial_pod_configs:
                pod = Pod(
                    name=pod_config['name'],
                    cpu_request=pod_config['cpu_request'],
                    memory_request=pod_config['memory_request'],
                    gpu_request=pod_config['gpu_request']
                )
                self.pods.append(pod)
            
            # 检查是否需要打乱pod顺序
            shuffle_pods = self.config.get('pod_generation', {}).get('shuffle_pods', False)
            if shuffle_pods:
                if seed is not None:
                    # 使用提供的种子创建一个新的Random实例，确保一致性
                    rng = random.Random(seed)
                    rng.shuffle(self.pods)
                else:
                    # 没有种子时，使用默认的random模块打乱
                    random.shuffle(self.pods)
        
        # 初始化队列
        self.current_round_queue = self.pods.copy()
        self.next_round_queue = []
        self.current_pod_idx = 0
        
        # 返回初始状态
        return self.get_state()
    
    def get_state(self) -> Dict[str, Any]:
        """获取当前集群状态。
        
        返回:
            Dict: 包含当前Pod和所有节点状态的字典
        """
        # 如果当前轮次队列为空，尝试开始新一轮
        if not self.current_round_queue or self.current_pod_idx >= len(self.current_round_queue):
            # 检查是否有下一轮的Pod
            if self.next_round_queue:
                # 检查是否达到最大轮次限制（新增）
                if self.round_count + 1 >= self.max_rounds:
                    logger.info(f"达到最大轮次限制 ({self.max_rounds})，终止episode")
                    return self._get_terminal_state()
                
                # 检查是否有任何Pod能被调度
                if self._check_any_pod_schedulable(self.next_round_queue):
                    # 检查当前轮次是否有调度Pod
                    if self.round_scheduled_count == 0:
                        # 本轮没有调度任何Pod，增加连续无效轮次计数
                        self.consecutive_ineffective_rounds += 1
                        logger.warning(f"第 {self.round_count} 轮未调度任何Pod，连续无效轮次: {self.consecutive_ineffective_rounds}")
                    else:
                        # 本轮有调度Pod，重置连续无效轮次计数
                        self.consecutive_ineffective_rounds = 0
                        logger.info(f"第 {self.round_count} 轮成功调度了 {self.round_scheduled_count} 个Pod")
                    
                    # 开始新一轮
                    self.current_round_queue = self.next_round_queue
                    self.next_round_queue = []
                    self.current_pod_idx = 0
                    self.round_count += 1
                    self.round_scheduled_count = 0  # 重置当前轮次调度计数
                    
                    # 记录轮次信息
                    logger.info(f"开始第 {self.round_count} 轮调度，队列长度: {len(self.current_round_queue)}")
                    
                    # 检查是否超过最大连续无效轮次
                    if self.consecutive_ineffective_rounds >= self.max_ineffective_rounds:
                        logger.warning(f"达到最大连续无效轮次限制 ({self.max_ineffective_rounds})，终止episode")
                        return self._get_terminal_state()
                else:
                    # 没有Pod能被调度，返回终止状态
                    return self._get_terminal_state()
            else:
                # 没有更多Pod需要调度
                return self._get_terminal_state()
        
        # 获取当前Pod
        current_pod = self.current_round_queue[self.current_pod_idx]
        
        # 生成动作掩码
        if self.enable_skip_action:
            action_mask = np.zeros(len(self.nodes) + 1)  # 最后一位表示"不调度"选项
            action_mask[-1] = 1  # "不调度"选项始终可行
        else:
            action_mask = np.zeros(len(self.nodes))
        
        # 检查哪些节点可以容纳当前Pod
        has_valid_node = False
        for i, node in enumerate(self.nodes):
            if node.can_fit(current_pod):
                action_mask[i] = 1
                has_valid_node = True
        
        # 如果禁用skip action且没有可用节点，需要特殊处理
        if not self.enable_skip_action and not has_valid_node:
            # 允许选择第一个节点（会在step中被处理为跳过）
            action_mask[0] = 1
        
        return {
            'current_pod': get_pod_state(current_pod, self.nodes),
            'nodes': get_node_states(self.nodes, current_pod, self.node_feature_mode),  # 传递feature_mode
            'action_mask': action_mask,
            'done': False,
            'round_count': self.round_count
        }
    
    def _get_terminal_state(self) -> Dict[str, Any]:
        """获取终止状态。"""
        return {
            'current_pod': None,
            'nodes': get_node_states(self.nodes, feature_mode=self.node_feature_mode),  # 传递feature_mode
            'action_mask': np.zeros(len(self.nodes) + 1),
            'done': True,
            'round_count': self.round_count
        }
    
    def _check_any_pod_schedulable(self, pod_list: List[Pod]) -> bool:
        """检查列表中是否有任何Pod能被调度到任何节点。
        
        参数:
            pod_list: Pod列表
            
        返回:
            bool: 如果有Pod能被调度，则返回True
        """
        for pod in pod_list:
            for node in self.nodes:
                if node.can_fit(pod):
                    return True
        return False
    
    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """执行一步调度决策。
        
        参数:
            action: 调度决策，取值范围[0, num_nodes]，
                   其中[0, num_nodes-1]表示节点索引，num_nodes表示不调度
                   
        返回:
            Tuple: (next_state, reward, done, info)
        """
        # 检查是否已达到最大轮次限制（新增）
        if self.round_count >= self.max_rounds:
            logger.warning(f"已达到最大轮次限制 ({self.max_rounds})，强制终止")
            state = self._get_terminal_state()
            # 计算终端奖励
            reward = self._calculate_terminal_reward()
            return state, reward, True, self._get_info(max_rounds_reached=True)
        
        # 检查是否已达到最大连续无效轮次
        if self.consecutive_ineffective_rounds >= self.max_ineffective_rounds:
            logger.warning(f"已达到最大连续无效轮次限制 ({self.max_ineffective_rounds})，强制终止")
            state = self._get_terminal_state()
            # 计算惩罚奖励
            reward = -self.round_penalty  # 给予严厉惩罚
            return state, reward, True, self._get_info(force_termination=True)
            
        # 如果当前没有Pod待调度，返回终止状态
        if not self.current_round_queue or self.current_pod_idx >= len(self.current_round_queue):
            state = self.get_state()
            return state, 0.0, True, self._get_info()
        
        # 获取当前Pod
        current_pod = self.current_round_queue[self.current_pod_idx]
        scheduled = False
        
        # 执行调度决策
        is_skip_action = (self.enable_skip_action and action == len(self.nodes))
        
        if not is_skip_action and action < len(self.nodes):  # 选择节点
            node = self.nodes[action]
            if node.can_fit(current_pod):
                # 调度Pod到节点
                node.allocate(current_pod)
                self.scheduled_pods.append(current_pod)
                scheduled = True
                # 增加当前轮次成功调度计数
                self.round_scheduled_count += 1
        elif is_skip_action:  # 选择不调度（仅在启用skip action时）
            # 检查是否有任何节点可以容纳当前Pod
            has_feasible_node = any(node.can_fit(current_pod) for node in self.nodes)
            
            if has_feasible_node:
                # 有节点可用但选择跳过 - 策略性跳过
                self.strategic_skip_count += 1
            else:
                # 没有节点可用 - 被迫跳过
                self.forced_skip_count += 1
            
            self.total_skip_count += 1
            
            # 将Pod添加到下一轮队列
            self.next_round_queue.append(current_pod)
        elif not self.enable_skip_action and not scheduled:
            # 如果禁用skip action且无法调度，直接跳过该Pod
            # 不将其加入下一轮队列
            pass
        
        # 移动到下一个Pod
        self.current_pod_idx += 1
        
        # 计算即时奖励
        reward = self._calculate_step_reward(scheduled, action)
        
        # 检查是否完成当前轮次
        if self.current_pod_idx >= len(self.current_round_queue):
            # 当前轮次结束，检查是否需要开始新一轮
            # 仅在启用skip action时才有下一轮
            if self.enable_skip_action and self.next_round_queue and self._check_any_pod_schedulable(self.next_round_queue):
                # 检查是否达到最大轮次限制（新增）
                if self.round_count + 1 >= self.max_rounds:
                    logger.info(f"即将达到最大轮次限制 ({self.max_rounds})，结束episode")
                    done = True
                    # 添加终端奖励
                    reward += self._calculate_terminal_reward()
                else:
                    # 检查当前轮次是否有调度Pod
                    if self.round_scheduled_count == 0:
                        # 本轮没有调度任何Pod，增加连续无效轮次计数
                        self.consecutive_ineffective_rounds += 1
                        logger.warning(f"第 {self.round_count} 轮未调度任何Pod，连续无效轮次: {self.consecutive_ineffective_rounds}")
                    else:
                        # 本轮有调度Pod，重置连续无效轮次计数
                        self.consecutive_ineffective_rounds = 0
                        logger.info(f"第 {self.round_count} 轮成功调度了 {self.round_scheduled_count} 个Pod")
                    
                    # 开始新一轮
                    self.current_round_queue = self.next_round_queue
                    self.next_round_queue = []
                    self.current_pod_idx = 0
                    self.round_count += 1
                    self.round_scheduled_count = 0  # 重置当前轮次调度计数
                    
                    # 记录轮次转换
                    logger.info(f"完成第 {self.round_count-1} 轮，开始第 {self.round_count} 轮，队列长度: {len(self.current_round_queue)}")
                    
                    # 检查是否超过最大连续无效轮次
                    if self.consecutive_ineffective_rounds >= self.max_ineffective_rounds:
                        logger.warning(f"达到最大连续无效轮次限制 ({self.max_ineffective_rounds})，终止episode")
                        done = True
                        # 添加轮次惩罚
                        reward -= self.round_penalty
                    else:
                        done = False
            else:
                # 所有Pod都已调度完成或无法调度
                done = True
                # 添加终端奖励
                reward += self._calculate_terminal_reward()
        else:
            done = False
        
        # 如果所有Pod都已经被调度，也应该结束
        if len(self.scheduled_pods) == len(self.pods):
            done = True
            if reward == self._calculate_step_reward(scheduled, action):
                # 如果还没有添加终端奖励，现在添加
                reward += self._calculate_terminal_reward()
        
        # 获取下一个状态
        next_state = self.get_state()
        
        # 准备信息字典
        info = self._get_info()
        info['scheduled'] = scheduled
        info['round_count'] = self.round_count
        info['unschedulable_pods'] = len(self.next_round_queue)
        info['consecutive_ineffective_rounds'] = self.consecutive_ineffective_rounds
        
        return next_state, reward, done, info
    
    def _calculate_step_reward(self, scheduled: bool, action: int) -> float:
        """计算单步奖励。
        
        参数:
            scheduled: 是否成功调度
            action: 执行的动作
            
        返回:
            float: 奖励值
        """
        if self.enable_skip_action and action == len(self.nodes):  # 选择不调度
            # 更小的惩罚，因为有时不调度可能是正确的选择
            return -0.1
        elif scheduled:  # 成功调度到节点
            # 根据调度的Pod是否需要GPU来给予不同奖励
            current_pod_idx = self.current_pod_idx - 1  # 已经移动到下一个了
            if 0 <= current_pod_idx < len(self.current_round_queue):
                pod = self.current_round_queue[current_pod_idx]
                if pod.gpu_request > 0:
                    # GPU Pod调度成功，给予更高奖励
                    return 5.0
                else:
                    # 非GPU Pod调度成功
                    return 0.5
            return 1.0  # 默认奖励
        else:  # 调度失败（通过动作掩码机制应该避免）
            return -1.0
    
    def _calculate_terminal_reward(self) -> float:
        """计算终端奖励（基于GPU分配率和Pod成功率）。
        
        返回:
            float: 终端奖励值
        """
        # 计算GPU分配率（主要指标）
        gpu_allocation_rate = calculate_gpu_allocation_rate(self.nodes)
        
        # 计算Pod调度成功率
        pod_success_rate = len(self.scheduled_pods) / len(self.pods) if self.pods else 0
        
        # 计算步数效率奖励（步数越少越好）
        # 理想情况下，每个Pod只需要一步就能调度
        ideal_steps = len(self.pods)
        actual_steps = self.current_pod_idx + self.round_count * len(self.pods)
        # 避免除零错误
        if ideal_steps > 0:
            step_efficiency = ideal_steps / max(actual_steps, ideal_steps)
        else:
            step_efficiency = 1.0
        
        # 加权组合奖励
        # GPU分配率权重最高，Pod成功率和步数效率权重较低
        gpu_weight = 100.0     # 降低权重，使其与pod_weight平衡
        pod_weight = 100.0     # Pod成功率权重（提高权重）
        step_weight = 20.0     # 提高步数效率权重
        
        # 轮次惩罚
        round_penalty = 0.0
        if self.round_count > 1:
            # 对于max_rounds=1的情况，如果用了第二轮应该给予严厉惩罚
            # 但实际上如果max_rounds=1，不应该进入第二轮
            # 每多一轮增加惩罚（非线性增长）
            round_penalty = (self.round_count - 1) * self.round_penalty
        
        total_reward = (
            gpu_weight * gpu_allocation_rate +
            pod_weight * pod_success_rate +
            step_weight * step_efficiency -
            round_penalty
        )
        
        # 记录各组成部分，便于调试
        self._reward_components = {
            'gpu_allocation_rate': gpu_allocation_rate,
            'pod_success_rate': pod_success_rate,
            'step_efficiency': step_efficiency,
            'round_penalty': round_penalty,
            'weighted_gpu': gpu_weight * gpu_allocation_rate,
            'weighted_pod': pod_weight * pod_success_rate,
            'weighted_step': step_weight * step_efficiency,
            'total': total_reward
        }
        
        return total_reward
    
    def _get_info(self, force_termination: bool = False, max_rounds_reached: bool = False) -> Dict[str, Any]:
        """获取当前状态的附加信息。
        
        参数:
            force_termination: 是否因最大连续无效轮次限制而强制终止
            max_rounds_reached: 是否因达到最大轮次限制而终止（新增）
            
        返回:
            Dict: 附加信息字典
        """
        # 计算指标
        gpu_allocation_rate = calculate_gpu_allocation_rate(self.nodes)
        pod_success_rate = len(self.scheduled_pods) / len(self.pods) if self.pods else 0
        
        # 统计资源用量
        total_gpu_capacity = sum(node.gpu_capacity for node in self.nodes)
        total_gpu_used = sum(node.gpu_used for node in self.nodes)
        
        info = {
            'gpu_allocation_rate': gpu_allocation_rate,
            'pod_success_rate': pod_success_rate,
            'total_pods': len(self.pods),
            'scheduled_pods': len(self.scheduled_pods),
            'pending_pods': len(self.current_round_queue)+len(self.next_round_queue),
            'total_gpu_capacity': total_gpu_capacity,
            'total_gpu_used': total_gpu_used,
            'round_count': self.round_count,
            'consecutive_ineffective_rounds': self.consecutive_ineffective_rounds,
            'round_scheduled_count': self.round_scheduled_count,
            'force_terminated': force_termination,  # 是否因最大连续无效轮次而强制终止
            'max_rounds_reached': max_rounds_reached,  # 是否因最大轮次限制而终止（新增）
            # Skip action详细统计
            'strategic_skip_count': self.strategic_skip_count,
            'forced_skip_count': self.forced_skip_count,
            'total_skip_count': self.total_skip_count
        }
        
        # 如果有奖励组成信息，也添加进去
        if hasattr(self, '_reward_components'):
            info['reward_components'] = self._reward_components
        
        return info
    
    def clone(self) -> 'StaticCluster':
        """创建当前集群状态的深拷贝。
        
        返回:
            StaticCluster: 集群状态的深拷贝
        """
        return deepcopy(self)