# environment/scheduler_env.py
"""Kubernetes调度强化学习环境，符合OpenAI Gym接口。

Path: simplified_scheduler/environment/scheduler_env.py
"""

import numpy as np
from typing import Dict, Any, Tuple, List, Optional, Union
import gym
from gym import spaces

from environment.static_cluster import StaticCluster


class K8sSchedulerEnv(gym.Env):
    """Kubernetes调度强化学习环境，符合OpenAI Gym接口。
    
    该环境实现了一个K8s式的调度器模拟，支持轮询调度机制。
    环境采用静态横截面模型，在每个episode开始时生成所有Pod和节点，
    然后依次尝试调度每个Pod，对于无法立即调度的Pod，会在下一轮继续尝试。
    
    属性:
        cluster: 静态集群实例
        action_space: 动作空间
        observation_space: 观察空间
        reward_weights: 奖励权重
    """
    
    metadata = {'render.modes': ['human', 'ansi']}
    
    def __init__(self, config: Dict[str, Any]):
        """初始化环境。
        
        参数:
            config: 环境配置
        """
        super(K8sSchedulerEnv, self).__init__()
        
        # 创建静态集群
        self.cluster = StaticCluster(config)
        
        # 检查是否启用skip action
        self.enable_skip_action = config.get('enable_skip_action', True)
        
        # 定义动作空间（节点数量 + 1，最后一个表示"不调度"）
        if self.enable_skip_action:
            self.action_space = spaces.Discrete(len(self.cluster.nodes) + 1)
        else:
            self.action_space = spaces.Discrete(len(self.cluster.nodes))
        
        # 获取节点特征维度
        env_params = config.get('environment_params', {})
        node_feature_mode = env_params.get('node_feature_mode', 'full')
        node_feature_dim = 3 if node_feature_mode == 'simple' else 9
        
        # 定义观察空间
        pod_feature_dim = 3
        
        self.observation_space = spaces.Dict({
            'current_pod': spaces.Box(
                low=0, high=1, 
                shape=(pod_feature_dim,),
                dtype=np.float32
            ),
            'nodes': spaces.Box(
                low=-1, high=1, 
                shape=(len(self.cluster.nodes), node_feature_dim),  # 使用动态维度
                dtype=np.float32
            ),
            'action_mask': spaces.Box(
                low=0, high=1,
                shape=(self.action_space.n,),
                dtype=np.float32
            ),
            'round_count': spaces.Discrete(100)
        })
        
        # 奖励权重
        self.reward_weights = config.get('reward_weights', {
            'gpu_allocation': 10.0,
            'pod_success': 5.0
        })
    
    def reset(self, seed=None) -> Dict[str, np.ndarray]:
        """重置环境到初始状态。
        
        参数:
            seed: 随机种子，用于打乱pod顺序
            
        返回:
            Dict[str, np.ndarray]: 初始观察状态
        """
        # 重置集群，传递种子
        state = self.cluster.reset(seed=seed)
        
        # 转换为numpy数组
        return self._process_state(state)
    
    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        """执行一步环境交互。
        
        参数:
            action: 动作，表示选择的节点索引(0~n-1)或不调度(n)
            
        返回:
            Tuple: (observation, reward, done, info)
                - observation: 新的观察状态
                - reward: 奖励值
                - done: 是否结束
                - info: 附加信息
        """
        # 执行动作
        state, reward, done, info = self.cluster.step(action)
        
        # 转换为numpy数组
        observation = self._process_state(state)
        
        return observation, reward, done, info
    
    def _process_state(self, state: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """处理状态，将列表转换为numpy数组。
        
        参数:
            state: 原始状态字典
            
        返回:
            Dict[str, np.ndarray]: 处理后的状态字典
        """
        processed = {}
        
        if state['current_pod'] is not None:
            processed['current_pod'] = np.array(state['current_pod'], dtype=np.float32)
        else:
            # 如果没有当前Pod（所有Pod已调度），提供一个全零向量
            processed['current_pod'] = np.zeros(3, dtype=np.float32)
            
        processed['nodes'] = np.array(state['nodes'], dtype=np.float32)
        processed['action_mask'] = np.array(state['action_mask'], dtype=np.float32)
        processed['round_count'] = np.array(state.get('round_count', 0), dtype=np.int32)
        
        return processed
    
    def render(self, mode: str = 'human') -> Optional[str]:
        """渲染环境当前状态。
        
        参数:
            mode: 渲染模式，默认为'human'
            
        返回:
            Optional[str]: 如果mode为'human'，返回None；如果mode为'ansi'，返回状态字符串
        """
        info = self.cluster._get_info()
        
        output_str = "\n=== K8s Scheduler Environment ===\n"
        output_str += f"Nodes: {len(self.cluster.nodes)}\n"
        output_str += f"Total Pods: {info['total_pods']}\n"
        output_str += f"Scheduled Pods: {info['scheduled_pods']} ({info['pod_success_rate']:.2f})\n"
        output_str += f"Pending Pods: {info['pending_pods']}\n"
        output_str += f"GPU Allocation Rate: {info['gpu_allocation_rate']:.2f}\n"
        output_str += f"GPU Usage: {info['total_gpu_used']}/{info['total_gpu_capacity']}\n"
        output_str += f"Current Round: {info['round_count']}\n"
        
        # 打印当前Pod信息
        if self.cluster.current_pod_idx < len(self.cluster.current_round_queue):
            current_pod = self.cluster.current_round_queue[self.cluster.current_pod_idx]
            output_str += f"\nCurrent Pod: {current_pod}\n"
        else:
            output_str += "\nAll pods scheduled or skipped.\n"
        
        # 打印节点状态
        output_str += "\nNode Status:\n"
        for i, node in enumerate(self.cluster.nodes):
            usage = node.get_resource_usage_ratios()
            pod_count = len(node.pods)
            output_str += f"  Node {i}: CPU: {usage['cpu']:.2f}, Memory: {usage['memory']:.2f}, GPU: {usage['gpu']:.2f}, Pods: {pod_count}\n"
        
        if mode == 'human':
            print(output_str)
            return None
        else:  # mode == 'ansi'
            return output_str
    
    def get_action_mask(self) -> np.ndarray:
        """获取当前状态的动作掩码。
        
        返回:
            np.ndarray: 动作掩码，维度为(节点数+1)，值为0或1
        """
        state = self.cluster.get_state()
        return np.array(state['action_mask'], dtype=np.float32)
    
    def close(self):
        """清理环境资源。"""
        pass