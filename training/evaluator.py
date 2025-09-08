# training/evaluator.py
"""Evaluator class for evaluating the performance of reinforcement learning models.

Path: simplified_scheduler/training/evaluator.py
"""

import os
import pickle
import time
import numpy as np
import torch
import json
import logging
from typing import Dict, List, Any, Optional, Tuple, Callable
from datetime import datetime
from collections import defaultdict
import random

from environment import K8sSchedulerEnv
from models import PPOAgent
from entities.node import Node
from entities.utils import (
    get_best_fit_node, 
    calculate_gpu_allocation_rate,
    calculate_resource_imbalance,
    filter_nodes_for_pod
)

# Note: visualization modules are conditionally imported when needed
# These modules may not exist in the open-source version

# Import visualization modules and baseline policy modules
from training.visualization import SchedulerVisualization
from training.baseline_policies import BaselinePolicies

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("evaluation.log"),
        logging.StreamHandler()
    ],
    encoding="utf-8"
)
logger = logging.getLogger("Evaluator")


class Evaluator:
    """Evaluator class for evaluating the performance of reinforcement learning models.
    
    Attributes:
        env: Scheduling environment
        agent: PPO agent
        config: Configuration dictionary
        output_dir: Output directory
        device: Computing device
        baseline_only: Whether to evaluate only baseline strategies
        baseline_policies: Baseline policy instance
        episode_seeds: Store episode random seed sequence
        detailed_metrics_dir: Detailed metrics save directory
    """
    
    def __init__(self, 
                config: Dict[str, Any], 
                output_dir: str,
                model_path: Optional[str] = None,
                device: torch.device = None,
                debug_mode: bool = False,
                baseline_only: bool = False):
        """Initialize evaluator.
        
        Args:
            config: Configuration dictionary
            output_dir: Output directory
            model_path: Model path, if provided then load model
            device: Computing device
            debug_mode: Whether to enable debug mode
            baseline_only: Whether to evaluate only baseline strategies (no need to load model)
        """
        self.config = config
        self.output_dir = output_dir
        self.device = device or torch.device('cpu')
        self.debug_mode = debug_mode
        self.baseline_only = baseline_only
   
        # ===== Add: get base seed from configuration =====
        self.base_seed = config.get('seed', 42)
        logger.info(f"Evaluator initialization: using base seed {self.base_seed}")
        
        # Create environment
        self.env = K8sSchedulerEnv(config)
        
        # Create baseline policy instance
        self.baseline_policies = BaselinePolicies(self.env)
        
        # Used to store episode random seed sequence
        self.episode_seeds = []
        
        # If not baseline_only mode, then create and load model
        if not baseline_only:
            # Create PPO agent - decide whether to include skip action based on config
            if config.get('enable_skip_action', True):
                action_dim = len(self.env.cluster.nodes) + 1  # Number of nodes + 1 (no scheduling option)
            else:
                action_dim = len(self.env.cluster.nodes)  # Only number of nodes
            
            # Get feature dimensions
            env_params = config.get('environment_params', {})
            node_feature_mode = env_params.get('node_feature_mode', 'full')
            
            # PPO parameters
            ppo_params = config.get('ppo_params', {})
            node_feat_dim = ppo_params.get('node_feat_dim', 9)  # Get from config, default 9
            pod_feat_dim = ppo_params.get('pod_feat_dim', 3)   # Get from config, default 3
            
            hidden_dim = ppo_params.get('hidden_dim', 64)
            use_attention = ppo_params.get('use_attention', True)  # New
            lr_actor = ppo_params.get('lr_actor', 0.0003)
            lr_critic = ppo_params.get('lr_critic', 0.0003)
            gamma = ppo_params.get('gamma', 0.99)
            gae_lambda = ppo_params.get('gae_lambda', 0.95)
            policy_clip = ppo_params.get('policy_clip', 0.2)
            update_epochs = ppo_params.get('update_epochs', 4)
            batch_size = ppo_params.get('batch_size', 32)
            entropy_coef = ppo_params.get('entropy_coef', 0.01)
            value_coef = ppo_params.get('value_coef', 0.5)

            
            self.agent = PPOAgent(
                action_dim=action_dim,
                node_feat_dim=node_feat_dim,
                pod_feat_dim=pod_feat_dim,
                hidden_dim=hidden_dim,
                use_attention=use_attention,
                lr_actor=lr_actor,
                lr_critic=lr_critic,
                gamma=gamma,
                gae_lambda=gae_lambda,
                policy_clip=policy_clip,
                value_coef=value_coef,
                entropy_coef=entropy_coef,
                update_epochs=update_epochs,
                batch_size=batch_size,
                device=self.device
            )
            
            # If model path is provided, load model
            if model_path:
                self.load_model(model_path)
        else:
            self.agent = None
        
        # Create directory structure
        self.plots_dir = os.path.join(output_dir, 'plots')
        self.eval_logs_dir = os.path.join(output_dir, 'eval_logs')
        self.detailed_dir = os.path.join(output_dir, 'detailed_results')
        self.detailed_metrics_dir = os.path.join(output_dir, 'detailed_metrics')  # New: detailed metrics directory
        
        for directory in [self.plots_dir, self.eval_logs_dir, self.detailed_dir, self.detailed_metrics_dir]:
            os.makedirs(directory, exist_ok=True)
        
        # Initialize replay related attributes
        self.enable_replay = False
        self.replay_format = 'terminal'
        self.replay_files = []
        self.replay_dir = os.path.join(output_dir, 'replays')
        
        # Create visualizer
        self.visualizer = SchedulerVisualization(output_dir)
                
        logger.info(f"Evaluator initialization completed, device: {device}, baseline_only: {baseline_only}")
    
    def load_model(self, model_path: str):
        """Load model.
        
        Args:
            model_path: Model path
        """
        if self.baseline_only:
            logger.warning("No need to load model in baseline_only mode")
            return
            
        self.agent.load(model_path)
        logger.info(f"Model loaded: {model_path}")
    
    def _print_initial_state(self, episode_num: int):
        """Print initial state of episode.
        
        Args:
            episode_num: Episode number
        """
        logger.info(f"\n=== Episode {episode_num} Initial State ===")
        
        # Print node states
        logger.info("Node states:")
        for i, node in enumerate(self.env.cluster.nodes):
            usage = node.get_resource_usage_ratios()
            logger.info(f"  Node {i} ({node.name}):")
            logger.info(f"    Total capacity - CPU: {node.cpu_capacity}, Memory: {node.memory_capacity}, GPU: {node.gpu_capacity}")
            logger.info(f"    Used - CPU: {node.cpu_used}, Memory: {node.memory_used}, GPU: {node.gpu_used}")
            logger.info(f"    Usage rate - CPU: {usage['cpu']:.2f}, Memory: {usage['memory']:.2f}, GPU: {usage['gpu']:.2f}")
            logger.info(f"    Running Pod count: {len(node.pods)}")
        
        # Print Pod states
        logger.info(f"\nPod states (total: {len(self.env.cluster.pods)}):")
        for i, pod in enumerate(self.env.cluster.pods):
            logger.info(f"  Pod {i} ({pod.name}):")
            logger.info(f"    Resource request - CPU: {pod.cpu_request}, Memory: {pod.memory_request}, GPU: {pod.gpu_request}")
            logger.info(f"    Status: {pod.status}")
            if pod.node:
                logger.info(f"    Assigned to: {pod.node.name}")
        
        # Print queue states
        logger.info(f"\nCurrent round queue length: {len(self.env.cluster.current_round_queue)}")
        logger.info(f"Next round queue length: {len(self.env.cluster.next_round_queue)}")
        logger.info(f"Scheduling round: {self.env.cluster.round_count}")
        logger.info("=" * 50 + "\n")
    
    def _set_episode_seed(self, seed: int):
        """Set episode random seed.
        
        Args:
            seed: Random seed
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
    
    def evaluate(self, episodes: int = 10, render: bool = False, detailed: bool = False, 
                enable_replay: bool = False, replay_format: str = 'terminal',
                use_fixed_seeds: bool = True) -> Dict[str, Any]:
        """评估模型性能。
        
        参数:
            episodes: 评估回合数
            render: 是否渲染环境
            detailed: 是否生成详细分析
            enable_replay: 是否启用回放
            replay_format: 回放格式，'terminal'或'web'
            use_fixed_seeds: 是否使用固定的随机种子序列
            
        返回:
            Dict[str, Any]: 评估指标
        """
        if self.baseline_only:
            raise ValueError("Cannot evaluate RL model in baseline_only mode, please use compare_baselines_only() method")
            
        if not hasattr(self.agent, 'actor') or not hasattr(self.agent, 'critic'):
            raise ValueError("Agent not properly initialized. Please load model first.")
        
        # 配置回放
        self.configure_replay(enable_replay, replay_format)
        
        # ===== 修改：生成确定性种子序列 =====
        # 不再使用time.time()，而是基于base_seed生成
        self.episode_seeds = []
        for i in range(episodes):
            seed = self.base_seed + i * 1000
            self.episode_seeds.append(seed)
        logger.info(f"生成确定性种子序列: {self.episode_seeds[:3]}...")
        # =====================================
        
        logger.info(f"Starting evaluation, {episodes} episodes in total...")
        
        # 如果需要使用固定种子序列且种子序列存在，则使用它们
        if use_fixed_seeds and self.episode_seeds:
            logger.info(f"使用固定种子序列: {self.episode_seeds[:episodes]}")
        
        # 记录评估指标
        test_rewards = []
        test_gpu_rates = []
        test_pod_rates = []
        test_steps = []
        test_durations = []
        test_resource_imbalance = []
        test_skip_ratios = []
        test_strategic_skip_ratios = []  # 新增：记录策略性跳过比率
        test_node_usage = []  # 记录每个节点的使用情况
        test_round_counts = []  # 新增：记录调度轮次
        
        detailed_results = []  # 详细结果记录
        
        # 新增：记录每个episode的详细信息
        episode_records = []
        
        for episode in range(1, episodes + 1):
            # 如果使用固定种子序列，设置种子
            if use_fixed_seeds and episode <= len(self.episode_seeds):
                seed = self.episode_seeds[episode - 1]
                self._set_episode_seed(seed)
                logger.info(f"Episode {episode} 使用种子: {seed}")
            
            # 评估单个回合
            start_time = time.time()
            episode_metrics, episode_details = self._evaluate_episode(render=render, detailed=detailed, episode_num=episode)
            duration = time.time() - start_time
            
            # 记录评估指标
            test_rewards.append(episode_metrics['reward'])
            test_gpu_rates.append(episode_metrics['gpu_allocation_rate'])
            test_pod_rates.append(episode_metrics['pod_success_rate'])
            test_steps.append(episode_metrics['steps'])
            test_durations.append(duration)
            test_resource_imbalance.append(episode_metrics.get('resource_imbalance', 0))
            test_skip_ratios.append(episode_metrics.get('skip_ratio', 0))
            test_strategic_skip_ratios.append(episode_metrics.get('strategic_skip_ratio', 0))
            test_round_counts.append(episode_metrics.get('round_count', 1))
            
            # 记录节点使用情况
            if 'node_usage' in episode_metrics:
                test_node_usage.append(episode_metrics['node_usage'])
            
            # 保存详细结果
            if detailed:
                detailed_results.append(episode_details)
            
            # 新增：构建episode记录
            episode_record = {
                'episode': episode,
                'seed': seed if use_fixed_seeds and episode <= len(self.episode_seeds) else None,
                'reward': episode_metrics['reward'],
                'gpu_allocation_rate': episode_metrics['gpu_allocation_rate'],
                'pod_success_rate': episode_metrics['pod_success_rate'],
                'steps': episode_metrics['steps'],
                'duration': duration,
                'resource_imbalance': episode_metrics.get('resource_imbalance', 0),
                'skip_ratio': episode_metrics.get('skip_ratio', 0),
                'strategic_skip_ratio': episode_metrics.get('strategic_skip_ratio', 0),
                'round_count': episode_metrics.get('round_count', 1),
                'node_usage': episode_metrics.get('node_usage', []),
                'action_counts': episode_metrics.get('action_counts', {})
            }
            episode_records.append(episode_record)
            
            logger.info(
                f"回合 {episode}/{episodes}，"
                f"奖励: {episode_metrics['reward']:.2f}，"
                f"GPU率: {episode_metrics['gpu_allocation_rate']:.2f}，"
                f"Pod率: {episode_metrics['pod_success_rate']:.2f}，"
                f"步数: {episode_metrics['steps']}，"
                f"用时: {duration:.2f}s"
            )
        
        # 计算平均指标
        avg_reward = np.mean(test_rewards)
        avg_gpu_rate = np.mean(test_gpu_rates)
        avg_pod_rate = np.mean(test_pod_rates)
        avg_steps = np.mean(test_steps)
        avg_duration = np.mean(test_durations)
        avg_imbalance = np.mean(test_resource_imbalance)
        avg_skip_ratio = np.mean(test_skip_ratios)
        avg_strategic_skip_ratio = np.mean(test_strategic_skip_ratios)
        avg_round_count = np.mean(test_round_counts)
        
        # 计算标准差
        std_reward = np.std(test_rewards)
        std_gpu_rate = np.std(test_gpu_rates)
        std_pod_rate = np.std(test_pod_rates)
        std_steps = np.std(test_steps)
        std_imbalance = np.std(test_resource_imbalance)
        
        logger.info("\n评估结果:")
        logger.info(f"平均奖励: {avg_reward:.2f} ± {std_reward:.2f}")
        logger.info(f"平均GPU分配率: {avg_gpu_rate:.2f} ± {std_gpu_rate:.2f}")
        logger.info(f"平均Pod成功率: {avg_pod_rate:.2f} ± {std_pod_rate:.2f}")
        logger.info(f"平均步数: {avg_steps:.2f} ± {std_steps:.2f}")
        logger.info(f"平均资源不平衡度: {avg_imbalance:.2f} ± {std_imbalance:.2f}")
        logger.info(f"平均'不调度'比例: {avg_skip_ratio:.2f}")
        logger.info(f"平均调度轮次: {avg_round_count:.2f}")
        
        # 保存评估指标
        metrics = {
            'strategy': 'RL',
            'episodes': episodes,
            'timestamp': datetime.now().isoformat(),
            'episode_records': episode_records,  # 新增：保存每个episode的详细记录
            'rewards': test_rewards,
            'gpu_allocation_rates': test_gpu_rates,
            'pod_success_rates': test_pod_rates,
            'steps': test_steps,
            'durations': test_durations,
            'resource_imbalance': test_resource_imbalance,
            'skip_ratios': test_skip_ratios,
            'round_counts': test_round_counts,
            'averages': {
                'reward': float(avg_reward),
                'gpu_allocation_rate': float(avg_gpu_rate),
                'pod_success_rate': float(avg_pod_rate),
                'steps': float(avg_steps),
                'duration': float(avg_duration),
                'resource_imbalance': float(avg_imbalance),
                'skip_ratio': float(avg_skip_ratio),
                'strategic_skip_ratio': float(avg_strategic_skip_ratio),
                'round_count': float(avg_round_count)
            },
            'std_devs': {
                'reward': float(std_reward),
                'gpu_allocation_rate': float(std_gpu_rate),
                'pod_success_rate': float(std_pod_rate),
                'steps': float(std_steps),
                'resource_imbalance': float(std_imbalance)
            }
        }
        
        # 保存节点使用情况
        if test_node_usage:
            # 计算每个节点的平均使用率
            node_count = len(test_node_usage[0])
            avg_node_usage = []
            
            for node_idx in range(node_count):
                node_metrics = {
                    'cpu': np.mean([usage[node_idx]['cpu'] for usage in test_node_usage]),
                    'memory': np.mean([usage[node_idx]['memory'] for usage in test_node_usage]),
                    'gpu': np.mean([usage[node_idx]['gpu'] for usage in test_node_usage])
                }
                avg_node_usage.append(node_metrics)
            
            metrics['node_usage'] = avg_node_usage
        
        # 保存评估指标
        self._save_evaluation_metrics(metrics)
        
        # 新增：保存详细策略指标
        self._save_strategy_detailed_metrics('RL', metrics)
        
        # 保存详细结果
        if detailed:
            self._save_detailed_results(detailed_results)
        
        # 使用可视化器绘制评估结果
        self.visualizer.plot_evaluation_results(metrics, detailed_results if detailed else None)
        
        # 注意：不在这里可视化回放，而是由调用者决定何时可视化
        
        return metrics['averages']
    
    def _evaluate_episode(self, render: bool = False, detailed: bool = False, strategy_name: str = "RL", episode_num: int = 1) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """评估单个回合。
        
        参数:
            render: 是否渲染环境
            detailed: 是否收集详细信息
            strategy_name: 策略名称，用于回放
            episode_num: episode编号
                
        返回:
            Tuple[Dict[str, Any], Dict[str, Any]]: (回合指标, 详细结果)
        """
        episode_seed = self.base_seed + (episode_num - 1) * 1000

        state = self.env.reset(seed=episode_seed)

        # ========== 添加Pod序列验证打印 ==========
        if episode_num <= 5:  # 只打印前5个episodes
            print(f"\n{'='*60}")
            print(f"[Evaluator - {strategy_name}] Episode {episode_num} Pod序列信息:")
            print(f"使用的种子: {episode_seed}")
            print(f"{'='*60}")
            
            # 打印当前轮次的Pod队列
            if hasattr(self.env.cluster, 'current_round_queue'):
                pod_count = len(self.env.cluster.current_round_queue)
                print(f"总Pod数: {pod_count}")
                
                # 打印前10个Pod的详细信息
                print(f"前10个Pod的序列:")
                for i, pod in enumerate(self.env.cluster.current_round_queue[:10]):
                    print(f"  [{i}] {pod.name} - GPU:{pod.gpu_request}, CPU:{pod.cpu_request}, Mem:{pod.memory_request}")
                
                # 计算并打印Pod序列的"指纹"
                pod_fingerprint = hash(tuple(
                    (pod.name, pod.gpu_request, pod.cpu_request, pod.memory_request) 
                    for pod in self.env.cluster.current_round_queue
                ))
                print(f"\nPod序列指纹: {pod_fingerprint}")
            
            print(f"{'='*60}\n")
        # ========== 验证打印结束 ==========

        # 打印初始状态
        self._print_initial_state(episode_num)
        
        episode_reward = 0
        done = False
        step_count = 0
        
        # 用于收集详细数据
        step_data = []
        action_counts = defaultdict(int)
        skip_count = 0
        
        # 创建日志文件
        episode_id = int(time.time())
        log_file_path = os.path.join(self.eval_logs_dir, f'episode_{episode_id}.log')
        log_file = open(log_file_path, 'w')
        
        # 初始化回放收集器
        replay_collector = None
        if self.enable_replay:
            # Note: ReplayCollector is part of the visualization module
            # which may not be available in the open-source version
            try:
                from visualization.replay_collector import ReplayCollector
                replay_collector = ReplayCollector(self.output_dir, strategy_name)
                replay_collector.start_episode(
                    episode_id=episode_id,
                    total_pods=len(self.env.cluster.pods),
                    total_nodes=len(self.env.cluster.nodes)
                )
            except ImportError:
                logger.warning("ReplayCollector not available, disabling replay")
                replay_collector = None
        
        while not done:
            # 获取当前pod
            current_pod_idx = self.env.cluster.current_pod_idx
            current_pod = None
            if current_pod_idx < len(self.env.cluster.current_round_queue):  # 修改这里
                current_pod = self.env.cluster.current_round_queue[current_pod_idx]  # 修改这里
            
            # 记录当前步状态
            if detailed:
                step_state = {
                    'step': step_count,
                    'current_pod': None if current_pod is None else {
                        'name': current_pod.name,
                        'gpu_request': current_pod.gpu_request,
                        'cpu_request': current_pod.cpu_request,
                        'memory_request': current_pod.memory_request
                    },
                    'valid_actions': np.where(state['action_mask'] > 0)[0].tolist()
                }
            
            # 记录决策过程，帮助调试
            log_file.write(f"\n--- Step {step_count} ---\n")
            
            # 如果有Pod待调度，显示其信息
            if current_pod:
                log_file.write(f"Current Pod: {current_pod.name}, GPU Request={current_pod.gpu_request}, CPU Request={current_pod.cpu_request}, 内存 Request={current_pod.memory_request}\n")
                
                if detailed:
                    # 记录更多Pod详情
                    log_file.write(f"Pod状态: {current_pod.status}, 命名空间: {current_pod.namespace}, 优先级: {current_pod.priority}\n")
            
            # 记录有效动作
            if 'action_mask' in state:
                valid_actions = np.where(state['action_mask'] > 0)[0]
                log_file.write(f"Valid Actions: {valid_actions}\n")
            
            # 确定性策略选择动作
            action, action_prob, value = self.agent.select_action(state, evaluate=False)
            
            # 记录节点选择
            action_str = f"Node_{action}" if action < len(self.env.cluster.nodes) else "Skip Action"
            log_file.write(f"Chosen Action: {action_str}, Prob: {action_prob:.4f}\n")
            
            # 记录动作计数
            action_counts[action] += 1
            if action == len(self.env.cluster.nodes):  # "不调度"选项
                skip_count += 1
            
            # 执行动作
            next_state, reward, done, info = self.env.step(action)
            
            # 记录决策结果
            scheduled = info.get('scheduled', False)
            log_file.write(f"Decision Result - Reward: {reward:.2f}, Scheduled: {scheduled}\n")
            
            if detailed:
                # 记录决策结果
                step_state['action'] = action
                step_state['action_prob'] = action_prob
                step_state['reward'] = reward
                step_state['scheduled'] = scheduled
                step_state['value'] = value
                
                # 记录资源使用状况
                node_usage = []
                for node_idx, node in enumerate(self.env.cluster.nodes):
                    usage = node.get_resource_usage_ratios()
                    node_info = {
                        'node_idx': node_idx,
                        'cpu_usage': usage['cpu'],
                        'memory_usage': usage['memory'],
                        'gpu_usage': usage['gpu'],
                        'pods_count': len(node.pods)
                    }
                    node_usage.append(node_info)
                step_state['node_usage'] = node_usage
                
                # 额外性能指标
                step_state['gpu_allocation_rate'] = info.get('gpu_allocation_rate', 0)
                step_state['pod_success_rate'] = info.get('pod_success_rate', 0) if done else 0
                
                step_data.append(step_state)
            
            # 收集回放数据
            if self.enable_replay and replay_collector:
                # 收集当前Pod信息
                current_pod_info = None
                if current_pod:
                    current_pod_info = {
                        'name': current_pod.name,
                        'resources': {
                            'cpu': current_pod.cpu_request,
                            'memory': current_pod.memory_request,
                            'gpu': current_pod.gpu_request
                        },
                        'state_vector': state['current_pod'].tolist() if isinstance(state['current_pod'], np.ndarray) else state['current_pod']
                    }
                
                # 收集节点信息
                nodes_info = []
                for i, node in enumerate(self.env.cluster.nodes):
                    # 获取节点使用情况
                    usage = node.get_resource_usage_ratios()
                    
                    # 检查当前Pod是否可以调度到该节点
                    can_fit = False
                    if current_pod:
                        can_fit = node.can_fit(current_pod)
                    
                    node_info = {
                        'index': i,
                        'name': node.name,
                        'capacity': {
                            'cpu': node.cpu_capacity,
                            'memory': node.memory_capacity,
                            'gpu': node.gpu_capacity
                        },
                        'used': {
                            'cpu': node.cpu_used,
                            'memory': node.memory_used,
                            'gpu': node.gpu_used
                        },
                        'free_ratios': {
                            'cpu': 1 - usage['cpu'],
                            'memory': 1 - usage['memory'],
                            'gpu': 1 - usage['gpu']
                        },
                        'pods': [p.name for p in node.pods],
                        'can_fit': can_fit
                    }
                    
                    # 添加状态向量（如果存在）
                    if isinstance(state['nodes'], np.ndarray) and i < len(state['nodes']):
                        node_info['state_vector'] = state['nodes'][i].tolist()
                    
                    nodes_info.append(node_info)
                
                # 计算资源不平衡度（如果尚未计算）
                resource_imbalance = calculate_resource_imbalance(self.env.cluster.nodes)
                
                # 提取当前步骤指标
                metrics = {
                    'gpu_allocation_rate': info.get('gpu_allocation_rate', 0),
                    'resource_imbalance': resource_imbalance
                }
                
                # 生成完整的动作概率分布（如果可能）
                action_probs = None
                if hasattr(self.agent, 'actor'):
                    try:
                        # 尝试获取完整的动作概率分布
                        with torch.no_grad():
                            current_pod_tensor = torch.FloatTensor(state['current_pod']).unsqueeze(0).to(self.device)
                            nodes_tensor = torch.FloatTensor(state['nodes']).unsqueeze(0).to(self.device)
                            action_mask_tensor = torch.FloatTensor(state['action_mask']).unsqueeze(0).to(self.device)
                            
                            probs, _ = self.agent.actor(current_pod_tensor, nodes_tensor, action_mask_tensor)
                            action_probs = probs.squeeze().cpu().numpy().tolist()
                    except:
                        # 如果失败，回退到简单概率分布
                        action_probs = [0.0] * (len(self.env.cluster.nodes) + 1)
                        if 0 <= action < len(action_probs):
                            action_probs[action] = action_prob
                
                # 记录步骤
                replay_collector.record_step(
                    step=step_count,
                    current_pod=current_pod_info,
                    nodes=nodes_info,
                    action=action,
                    valid_actions=np.where(state['action_mask'] > 0)[0].tolist(),
                    action_probs=action_probs,
                    scheduled=scheduled,
                    reward=reward,
                    metrics=metrics
                )
                
            if render:
                render_result = self.env.render(mode='ansi')
                log_file.write("\n渲染环境:\n")
                log_file.write(render_result)
                log_file.write("\n")
            
            state = next_state
            episode_reward += reward
            step_count += 1
        
        # 收集节点使用情况
        node_usage = []
        for node in self.env.cluster.nodes:
            usage = node.get_resource_usage_ratios()
            node_usage.append(usage)
        
        # 计算资源不平衡度
        resource_imbalance = calculate_resource_imbalance(self.env.cluster.nodes)
        
        # 计算跳过动作比例
        skip_ratio = skip_count / step_count if step_count > 0 else 0
        
        # 获取详细的skip统计
        strategic_skip_count = info.get('strategic_skip_count', 0)
        forced_skip_count = info.get('forced_skip_count', 0)
        total_skip_count = info.get('total_skip_count', 0)
        
        # 计算策略性skip比率
        strategic_skip_ratio = strategic_skip_count / (step_count - forced_skip_count) if (step_count - forced_skip_count) > 0 else 0
        
        # 获取调度轮次
        round_count = info.get('round_count', 1)
        
        # 记录最终状态
        log_file.write(f"\n=== Episode 总结 ===\n")
        log_file.write(f"总奖励: {episode_reward:.4f}\n")
        log_file.write(f"GPU分配率: {info['gpu_allocation_rate']:.4f}\n")
        log_file.write(f"Pod成功率: {info['pod_success_rate']:.4f}\n")
        log_file.write(f"资源不平衡度: {resource_imbalance:.4f}\n")
        log_file.write(f"步数: {step_count}\n")
        log_file.write(f"跳过调度次数: {skip_count}/{step_count} ({skip_ratio:.2f})\n")
        log_file.write(f"策略性跳过: {strategic_skip_count} ({strategic_skip_ratio:.2f})\n")
        log_file.write(f"被迫跳过: {forced_skip_count}\n")
        log_file.write(f"调度轮次: {round_count}\n")
        
        # 记录节点最终状态
        log_file.write("\n节点最终状态:\n")
        for i, node in enumerate(self.env.cluster.nodes):
            usage = node.get_resource_usage_ratios()
            pod_count = len(node.pods)
            log_file.write(f"节点 {i}: CPU={usage['cpu']:.2f}, 内存={usage['memory']:.2f}, GPU={usage['gpu']:.2f}, Pod数量={pod_count}\n")
        
        log_file.close()
        
        # 完成回放记录
        if self.enable_replay and replay_collector:
            # 记录最终指标
            final_metrics = {
                'reward': episode_reward,
                'gpu_allocation_rate': info['gpu_allocation_rate'],
                'pod_success_rate': info['pod_success_rate'],
                'resource_imbalance': resource_imbalance,
                'skip_ratio': skip_ratio,
                'strategic_skip_ratio': strategic_skip_ratio,
                'strategic_skip_count': strategic_skip_count,
                'forced_skip_count': forced_skip_count,
                'total_skip_count': total_skip_count,
                'round_count': round_count
            }
            
            replay_file = replay_collector.finish_episode(final_metrics)
            self.replay_files.append(replay_file)
        
        # 回合指标
        episode_metrics = {
            'reward': episode_reward,
            'gpu_allocation_rate': info['gpu_allocation_rate'],
            'pod_success_rate': info['pod_success_rate'],
            'steps': step_count,
            'resource_imbalance': resource_imbalance,
            'skip_ratio': skip_ratio,
            'strategic_skip_ratio': strategic_skip_ratio,
            'strategic_skip_count': strategic_skip_count,
            'forced_skip_count': forced_skip_count,
            'total_skip_count': total_skip_count,
            'round_count': round_count,
            'node_usage': node_usage,
            'action_counts': dict(action_counts)
        }
        
        # 详细结果
        episode_details = {
            'step_data': step_data,
            'final_state': {
                'node_usage': node_usage,
                'resource_imbalance': resource_imbalance,
                'action_distribution': {str(k): v/step_count for k, v in action_counts.items()}
            }
        }
        
        return episode_metrics, episode_details
    
    def compare_with_baselines(self, episodes: int = 5, detailed: bool = True, 
                                enable_replay: bool = False, replay_format: str = 'terminal',
                                strategies: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """与基准方法进行比较。
        
        参数:
            episodes: 每种方法的评估回合数
            detailed: 是否生成详细分析
            enable_replay: 是否启用回放
            replay_format: 回放格式，'terminal'或'web'
            strategies: 要评估的策略列表，如果为None则评估所有策略
            
        返回:
            Dict[str, Dict[str, Any]]: 比较结果
        """
        if self.baseline_only:
            raise ValueError("Cannot evaluate RL model in baseline_only mode, please use compare_baselines_only() method")
            
        if not hasattr(self.agent, 'actor') or not hasattr(self.agent, 'critic'):
            raise ValueError("Agent not properly initialized. Please load model first.")
        
        # 配置回放
        self.configure_replay(enable_replay, replay_format)
        
        logger.info(f"开始与基准方法比较，每种方法{episodes}个回合...")
        
        # 生成episode种子序列
        self.episode_seeds = []
        for i in range(episodes):
            seed = self.base_seed + i * 1000
            self.episode_seeds.append(seed)
        logger.info(f"比较模式：生成确定性种子序列: {self.episode_seeds}")
        
        # 获取所有基线策略
        baselines = self.baseline_policies.get_all_policies()
        
        # 如果指定了策略列表，则只评估指定的策略
        if strategies:
            filtered_baselines = {}
            for strategy in strategies:
                if strategy in baselines:
                    filtered_baselines[strategy] = baselines[strategy]
                elif strategy == 'RL':
                    pass  # RL会单独评估
                else:
                    logger.warning(f"未知策略: {strategy}，已忽略")
            baselines = filtered_baselines
        
        # 结果集
        results = {}
        
        # 回放文件映射，用于存储每个策略的回放文件
        replay_files_by_strategy = {}
        
        # 新增：详细策略指标集合
        all_strategy_metrics = {}
        
        # 先评估RL模型，如果没有指定策略列表或者'RL'在策略列表中
        if not strategies or 'RL' in strategies:
            # 保存当前的回放文件列表
            original_replay_files = self.replay_files.copy()
            self.replay_files = []
            
            logger.info(f"\n评估 RL 策略...")
            
            # 注意：evaluate方法返回的是平均值，但它也保存了详细指标
            # 我们需要读取保存的详细指标文件
            rl_averages = self.evaluate(
                episodes=episodes, 
                detailed=detailed, 
                enable_replay=enable_replay, 
                replay_format=replay_format,
                use_fixed_seeds=True  # 使用固定种子序列
            )
            
            # 读取RL的详细指标（evaluate方法已经保存了）
            rl_detailed_metrics_path = os.path.join(self.detailed_metrics_dir, 'RL_detailed_metrics.json')
            if os.path.exists(rl_detailed_metrics_path):
                with open(rl_detailed_metrics_path, 'r') as f:
                    rl_detailed_metrics = json.load(f)
                    all_strategy_metrics['RL'] = rl_detailed_metrics
            
            results['RL'] = {
                'reward': rl_averages['reward'],
                'gpu_allocation_rate': rl_averages['gpu_allocation_rate'],
                'pod_success_rate': rl_averages['pod_success_rate'],
                'resource_imbalance': rl_averages.get('resource_imbalance', 0),
                'skip_ratio': rl_averages.get('skip_ratio', 0),
                'steps': rl_averages.get('steps', 0),
                'round_count': rl_averages.get('round_count', 1)
            }
            
            # 存储RL的回放文件
            if enable_replay and self.replay_files:
                replay_files_by_strategy['RL'] = self.replay_files.copy()
            
            # 清空回放文件列表，准备评估下一个策略
            self.replay_files = []
        
        # 评估基准方法
        baseline_detailed_results = {}
        
        for name, policy in baselines.items():
            logger.info(f"\n评估 {name} 策略...")
            
            # 清空回放文件列表，准备评估下一个策略
            self.replay_files = []
            
            baseline_metrics = self._evaluate_policy(
                policy, 
                episodes=episodes, 
                detailed=detailed, 
                strategy_name=name,
                use_fixed_seeds=True  # 使用固定种子序列
            )
            
            results[name] = {
                'reward': baseline_metrics['averages']['reward'],
                'gpu_allocation_rate': baseline_metrics['averages']['gpu_allocation_rate'],
                'pod_success_rate': baseline_metrics['averages']['pod_success_rate'],
                'resource_imbalance': baseline_metrics['averages'].get('resource_imbalance', 0),
                'skip_ratio': baseline_metrics['averages'].get('skip_ratio', 0),
                'steps': baseline_metrics['averages'].get('steps', 0),
                'round_count': baseline_metrics['averages'].get('round_count', 1)
            }
            
            # 保存详细策略指标
            all_strategy_metrics[name] = baseline_metrics
            
            if detailed and 'detailed_results' in baseline_metrics:
                baseline_detailed_results[name] = baseline_metrics['detailed_results']
            
            logger.info(
                f"{name} - 奖励: {results[name]['reward']:.2f}, "
                f"GPU率: {results[name]['gpu_allocation_rate']:.2f}, "
                f"Pod率: {results[name]['pod_success_rate']:.2f}, "
                f"不平衡度: {results[name]['resource_imbalance']:.2f}"
            )
            
            # 存储当前策略的回放文件
            if enable_replay and self.replay_files:
                replay_files_by_strategy[name] = self.replay_files.copy()
        
        # 保存比较结果
        comparison_path = os.path.join(self.output_dir, 'baseline_comparison.json')
        with open(comparison_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        logger.info(f"比较结果已保存到 {comparison_path}")
        
        # 新增：保存所有策略的详细指标
        self._save_all_strategies_metrics(all_strategy_metrics)
        
        # 使用可视化器绘制比较图表
        self.visualizer.plot_comparison_results(results)
        
        # 绘制详细比较图表
        if detailed and baseline_detailed_results:
            self.visualizer.plot_detailed_comparison(baseline_detailed_results)
        
        # 如果启用了回放，则提示用户选择要查看的策略回放
        if enable_replay and replay_files_by_strategy:
            self._handle_replay_selection(replay_files_by_strategy)
        
        return results

    def compare_baselines_only(self, episodes: int = 5, detailed: bool = True, 
                              enable_replay: bool = False, replay_format: str = 'terminal',
                              strategies: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """仅评估baseline策略，不评估RL模型。
        
        参数:
            episodes: 每种方法的评估回合数
            detailed: 是否生成详细分析
            enable_replay: 是否启用回放
            replay_format: 回放格式，'terminal'或'web'
            strategies: 要评估的策略列表，如果为None则评估所有策略
            
        返回:
            Dict[str, Dict[str, Any]]: 比较结果
        """
        # 配置回放
        self.configure_replay(enable_replay, replay_format)
        
        logger.info(f"开始评估baseline策略，每种方法{episodes}个回合...")
        
        # 生成episode种子序列
        self.episode_seeds = []
        for i in range(episodes):
            # 使用当前时间戳和episode索引生成种子
            seed = self.base_seed + i * 1000
            self.episode_seeds.append(seed)
        logger.info(f"生成episode种子序列: {self.episode_seeds}")
        
        # 获取所有基线策略
        baselines = self.baseline_policies.get_all_policies()
        
        # 如果指定了策略列表，则只评估指定的策略
        if strategies:
            filtered_baselines = {}
            for strategy in strategies:
                if strategy in baselines:
                    filtered_baselines[strategy] = baselines[strategy]
                else:
                    logger.warning(f"未知策略: {strategy}，已忽略")
            baselines = filtered_baselines
        
        # 结果集
        results = {}
        
        # 回放文件映射，用于存储每个策略的回放文件
        replay_files_by_strategy = {}
        
        # 新增：详细策略指标集合
        all_strategy_metrics = {}
        
        # 评估基准方法
        baseline_detailed_results = {}
        
        for name, policy in baselines.items():
            logger.info(f"\n评估 {name} 策略...")
            
            # 清空回放文件列表，准备评估下一个策略
            self.replay_files = []
            
            baseline_metrics = self._evaluate_policy(
                policy, 
                episodes=episodes, 
                detailed=detailed, 
                strategy_name=name,
                use_fixed_seeds=True  # 使用固定种子序列
            )
            
            results[name] = {
                'reward': baseline_metrics['averages']['reward'],
                'gpu_allocation_rate': baseline_metrics['averages']['gpu_allocation_rate'],
                'pod_success_rate': baseline_metrics['averages']['pod_success_rate'],
                'resource_imbalance': baseline_metrics['averages'].get('resource_imbalance', 0),
                'skip_ratio': baseline_metrics['averages'].get('skip_ratio', 0),
                'steps': baseline_metrics['averages'].get('steps', 0),
                'round_count': baseline_metrics['averages'].get('round_count', 1)
            }
            
            # 保存详细策略指标
            all_strategy_metrics[name] = baseline_metrics
            
            if detailed and 'detailed_results' in baseline_metrics:
                baseline_detailed_results[name] = baseline_metrics['detailed_results']
            
            logger.info(
                f"{name} - 奖励: {results[name]['reward']:.2f}, "
                f"GPU率: {results[name]['gpu_allocation_rate']:.2f}, "
                f"Pod率: {results[name]['pod_success_rate']:.2f}, "
                f"不平衡度: {results[name]['resource_imbalance']:.2f}"
            )
            
            # 存储当前策略的回放文件
            if enable_replay and self.replay_files:
                replay_files_by_strategy[name] = self.replay_files.copy()
        
        # 保存比较结果
        comparison_path = os.path.join(self.output_dir, 'baseline_comparison.json')
        with open(comparison_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        logger.info(f"比较结果已保存到 {comparison_path}")
        
        # 新增：保存所有策略的详细指标
        self._save_all_strategies_metrics(all_strategy_metrics)
        
        # 使用可视化器绘制比较图表（不包含RL）
        self.visualizer.plot_comparison_results(results)
        
        # 绘制详细比较图表
        if detailed and baseline_detailed_results:
            self.visualizer.plot_detailed_comparison(baseline_detailed_results)
        
        # 如果启用了回放，则提示用户选择要查看的策略回放
        if enable_replay and replay_files_by_strategy:
            self._handle_replay_selection(replay_files_by_strategy)
        
        return results

    def _evaluate_policy(self, policy_fn: Callable, episodes: int = 5, detailed: bool = False, 
                        strategy_name: str = "Baseline", use_fixed_seeds: bool = True) -> Dict[str, Any]:
        """评估自定义策略。
        
        参数:
            policy_fn: 策略函数，接收state返回action
            episodes: 评估回合数
            detailed: 是否生成详细分析
            strategy_name: 策略名称，用于回放
            use_fixed_seeds: 是否使用固定的随机种子序列
            
        返回:
            Dict[str, Any]: 评估指标
        """
        # 记录评估指标
        rewards = []
        gpu_rates = []
        pod_rates = []
        steps = []
        imbalances = []
        skip_ratios = []
        strategic_skip_ratios = []  # 新增：策略性skip比率
        round_counts = []
        durations = []
        detailed_results = []
        
        # 新增：记录每个episode的详细信息
        episode_records = []
        
        logger.info(f"开始评估 {strategy_name} 策略，共 {episodes} 回合...")
        
        # 如果需要使用固定种子序列且种子序列存在，则使用它们
        if use_fixed_seeds and self.episode_seeds:
            logger.info(f"使用固定种子序列: {self.episode_seeds[:episodes]}")
        
        for episode in range(1, episodes + 1):
            start_time = time.time()
            
            # 如果使用固定种子序列，设置种子
            # ===== 修改：使用确定性种子 =====
            episode_seed = self.base_seed + (episode - 1) * 1000
            
            # 使用确定性种子重置环境
            state = self.env.reset(seed=episode_seed)
            
            # ========== 添加Pod序列验证打印 ==========
            if episode <= 5:  # 只打印前5个episodes
                print(f"\n{'='*60}")
                print(f"[Evaluator-Policy - {strategy_name}] Episode {episode} Pod序列信息:")
                print(f"使用的种子: {episode_seed}")
                print(f"{'='*60}")
                
                # 打印当前轮次的Pod队列
                if hasattr(self.env.cluster, 'current_round_queue'):
                    pod_count = len(self.env.cluster.current_round_queue)
                    print(f"总Pod数: {pod_count}")
                    
                    # 打印前10个Pod的详细信息
                    print(f"前10个Pod的序列:")
                    for i, pod in enumerate(self.env.cluster.current_round_queue[:10]):
                        print(f"  [{i}] {pod.name} - GPU:{pod.gpu_request}, CPU:{pod.cpu_request}, Mem:{pod.memory_request}")
                    
                    # 计算并打印Pod序列的"指纹"
                    pod_fingerprint = hash(tuple(
                        (pod.name, pod.gpu_request, pod.cpu_request, pod.memory_request) 
                        for pod in self.env.cluster.current_round_queue
                    ))
                    print(f"\nPod序列指纹: {pod_fingerprint}")
                
                print(f"{'='*60}\n")
            # ========== 验证打印结束 ==========            
            
            # 打印初始状态
            self._print_initial_state(episode)
            
            episode_reward = 0
            done = False
            step_count = 0
            skip_count = 0
            action_counts = defaultdict(int)
            
            # 用于记录详细信息
            step_data = []
            
            # 初始化回放收集器
            replay_collector = None
            if self.enable_replay:
                # Note: ReplayCollector is part of the visualization module
                # which may not be available in the open-source version
                try:
                    from visualization.replay_collector import ReplayCollector
                    replay_collector = ReplayCollector(self.output_dir, strategy_name)
                    replay_collector.start_episode(
                        episode_id=int(time.time()),
                        total_pods=len(self.env.cluster.pods),
                        total_nodes=len(self.env.cluster.nodes)
                    )
                except ImportError:
                    logger.warning("ReplayCollector not available, disabling replay")
                    replay_collector = None
            
            while not done:
                # 获取当前pod
                current_pod_idx = self.env.cluster.current_pod_idx
                current_pod = None
                if current_pod_idx < len(self.env.cluster.current_round_queue):  
                    current_pod = self.env.cluster.current_round_queue[current_pod_idx]  
                
                # 记录详细信息
                if detailed:
                    step_info = {
                        'step': step_count,
                        'current_pod': None if current_pod is None else {
                            'name': current_pod.name,
                            'gpu_request': current_pod.gpu_request,
                            'cpu_request': current_pod.cpu_request,
                            'memory_request': current_pod.memory_request
                        },
                        'valid_actions': np.where(state['action_mask'] > 0)[0].tolist()
                    }
                
                # 使用自定义策略选择动作
                action = policy_fn(state)
                
                # 记录动作计数
                action_counts[action] += 1
                if action == len(self.env.cluster.nodes):
                    skip_count += 1
                
                # 执行动作
                next_state, reward, done, info = self.env.step(action)
                scheduled = info.get('scheduled', False)
                
                # 记录详细信息
                if detailed:
                    step_info['action'] = action
                    step_info['reward'] = reward
                    step_info['scheduled'] = scheduled
                    step_info['gpu_allocation_rate'] = info.get('gpu_allocation_rate', 0)
                    
                    # 记录节点状态
                    node_states = []
                    for node_idx, node in enumerate(self.env.cluster.nodes):
                        usage = node.get_resource_usage_ratios()
                        node_states.append({
                            'node_idx': node_idx,
                            'cpu_usage': usage['cpu'],
                            'memory_usage': usage['memory'],
                            'gpu_usage': usage['gpu']
                        })
                    step_info['node_states'] = node_states
                    
                    step_data.append(step_info)
                
                # 收集回放数据
                if self.enable_replay and replay_collector:
                    # 收集当前Pod信息
                    current_pod_info = None
                    if current_pod:
                        current_pod_info = {
                            'name': current_pod.name,
                            'resources': {
                                'cpu': current_pod.cpu_request,
                                'memory': current_pod.memory_request,
                                'gpu': current_pod.gpu_request
                            },
                            'state_vector': state['current_pod'].tolist() if isinstance(state['current_pod'], np.ndarray) else state['current_pod']
                        }
                    
                    # 收集节点信息
                    nodes_info = []
                    for i, node in enumerate(self.env.cluster.nodes):
                        # 获取节点使用情况
                        usage = node.get_resource_usage_ratios()
                        
                        # 检查当前Pod是否可以调度到该节点
                        can_fit = False
                        if current_pod:
                            can_fit = node.can_fit(current_pod)
                        
                        node_info = {
                            'index': i,
                            'name': node.name,
                            'capacity': {
                                'cpu': node.cpu_capacity,
                                'memory': node.memory_capacity,
                                'gpu': node.gpu_capacity
                            },
                            'used': {
                                'cpu': node.cpu_used,
                                'memory': node.memory_used,
                                'gpu': node.gpu_used
                            },
                            'free_ratios': {
                                'cpu': 1 - usage['cpu'],
                                'memory': 1 - usage['memory'],
                                'gpu': 1 - usage['gpu']
                            },
                            'pods': [p.name for p in node.pods],
                            'can_fit': can_fit
                        }
                        
                        # 添加状态向量（如果存在）
                        if isinstance(state['nodes'], np.ndarray) and i < len(state['nodes']):
                            node_info['state_vector'] = state['nodes'][i].tolist()
                        
                        nodes_info.append(node_info)
                    
                    # 计算资源不平衡度
                    resource_imbalance = calculate_resource_imbalance(self.env.cluster.nodes)
                    
                    # 提取当前步骤指标
                    metrics = {
                        'gpu_allocation_rate': info.get('gpu_allocation_rate', 0),
                        'resource_imbalance': resource_imbalance
                    }
                    
                    # 没有动作概率（基线算法）
                    action_probs = None
                    
                    # 记录步骤
                    replay_collector.record_step(
                        step=step_count,
                        current_pod=current_pod_info,
                        nodes=nodes_info,
                        action=action,
                        valid_actions=np.where(state['action_mask'] > 0)[0].tolist(),
                        action_probs=action_probs,
                        scheduled=scheduled,
                        reward=reward,
                        metrics=metrics
                    )
                
                state = next_state
                episode_reward += reward
                step_count += 1
            
            duration = time.time() - start_time
            
            # 计算资源不平衡度
            resource_imbalance = calculate_resource_imbalance(self.env.cluster.nodes)
            
            # 计算跳过比例
            skip_ratio = skip_count / step_count if step_count > 0 else 0
            
            # 获取详细的skip统计
            strategic_skip_count = info.get('strategic_skip_count', 0)
            forced_skip_count = info.get('forced_skip_count', 0)
            total_skip_count = info.get('total_skip_count', 0)
            
            # 计算策略性skip比率
            strategic_skip_ratio = strategic_skip_count / (step_count - forced_skip_count) if (step_count - forced_skip_count) > 0 else 0
            
            # 获取调度轮次
            round_count = info.get('round_count', 1)
            
            # 记录评估指标
            rewards.append(episode_reward)
            gpu_rates.append(info['gpu_allocation_rate'])
            pod_rates.append(info['pod_success_rate'])
            steps.append(step_count)
            imbalances.append(resource_imbalance)
            skip_ratios.append(skip_ratio)
            strategic_skip_ratios.append(strategic_skip_ratio)
            round_counts.append(round_count)
            durations.append(duration)
            
            # 构建episode记录
            episode_record = {
                'episode': episode,
                'seed': episode_seed,
                'reward': episode_reward,
                'gpu_allocation_rate': info['gpu_allocation_rate'],
                'pod_success_rate': info['pod_success_rate'],
                'steps': step_count,
                'duration': duration,
                'resource_imbalance': resource_imbalance,
                'skip_ratio': skip_ratio,
                'strategic_skip_ratio': strategic_skip_ratio,
                'strategic_skip_count': strategic_skip_count,
                'forced_skip_count': forced_skip_count,
                'total_skip_count': total_skip_count,
                'round_count': round_count,
                'action_counts': dict(action_counts)
            }
            episode_records.append(episode_record)
            
            # 完成回放记录
            if self.enable_replay and replay_collector:
                # 记录最终指标
                final_metrics = {
                    'reward': episode_reward,
                    'gpu_allocation_rate': info['gpu_allocation_rate'],
                    'pod_success_rate': info['pod_success_rate'],
                    'resource_imbalance': resource_imbalance,
                    'skip_ratio': skip_ratio,
                    'strategic_skip_ratio': strategic_skip_ratio,
                    'strategic_skip_count': strategic_skip_count,
                    'forced_skip_count': forced_skip_count,
                    'total_skip_count': total_skip_count,
                    'round_count': round_count
                }
                
                replay_file = replay_collector.finish_episode(final_metrics)
                # 确保将回放文件添加到列表中
                if replay_file:
                    self.replay_files.append(replay_file)
                    logger.info(f"已保存 {strategy_name} 策略的回放文件: {os.path.basename(replay_file)}")
            
            if detailed:
                episode_result = {
                    'episode': episode,
                    'reward': episode_reward,
                    'gpu_allocation_rate': info['gpu_allocation_rate'],
                    'pod_success_rate': info['pod_success_rate'],
                    'resource_imbalance': resource_imbalance,
                    'skip_ratio': skip_ratio,
                    'round_count': round_count,
                    'step_data': step_data
                }
                detailed_results.append(episode_result)
            
            logger.info(
                f"回合 {episode}/{episodes}, "
                f"奖励: {episode_reward:.2f}, "
                f"GPU率: {info['gpu_allocation_rate']:.2f}, "
                f"Pod率: {info['pod_success_rate']:.2f}, "
                f"不平衡度: {resource_imbalance:.2f}"
            )
        
        # 计算平均指标
        avg_reward = np.mean(rewards)
        avg_gpu_rate = np.mean(gpu_rates)
        avg_pod_rate = np.mean(pod_rates)
        avg_steps = np.mean(steps)
        avg_imbalance = np.mean(imbalances)
        avg_skip_ratio = np.mean(skip_ratios)
        avg_strategic_skip_ratio = np.mean(strategic_skip_ratios)
        avg_round_count = np.mean(round_counts)
        avg_duration = np.mean(durations)
        
        # 计算标准差
        std_reward = np.std(rewards)
        std_gpu_rate = np.std(gpu_rates)
        std_pod_rate = np.std(pod_rates)
        std_steps = np.std(steps)
        std_imbalance = np.std(imbalances)
        
        result = {
            'strategy': strategy_name,
            'episodes': episodes,
            'timestamp': datetime.now().isoformat(),
            'episode_records': episode_records,
            'rewards': rewards,
            'gpu_allocation_rates': gpu_rates,
            'pod_success_rates': pod_rates,
            'steps': steps,
            'durations': durations,
            'resource_imbalance': imbalances,
            'skip_ratios': skip_ratios,
            'strategic_skip_ratios': strategic_skip_ratios,
            'round_counts': round_counts,
            'averages': {
                'reward': float(avg_reward),
                'gpu_allocation_rate': float(avg_gpu_rate),
                'pod_success_rate': float(avg_pod_rate),
                'steps': float(avg_steps),
                'duration': float(avg_duration),
                'resource_imbalance': float(avg_imbalance),
                'skip_ratio': float(avg_skip_ratio),
                'strategic_skip_ratio': float(avg_strategic_skip_ratio),
                'round_count': float(avg_round_count)
            },
            'std_devs': {
                'reward': float(std_reward),
                'gpu_allocation_rate': float(std_gpu_rate),
                'pod_success_rate': float(std_pod_rate),
                'steps': float(std_steps),
                'resource_imbalance': float(std_imbalance)
            }
        }
        
        if detailed:
            result['detailed_results'] = detailed_results
        
        # 保存详细策略指标
        self._save_strategy_detailed_metrics(strategy_name, result)
        
        return result
    
    def _save_strategy_detailed_metrics(self, strategy_name: str, metrics: Dict[str, Any]):
        """保存单个策略的详细指标。
        
        参数:
            strategy_name: 策略名称
            metrics: 策略指标
        """
        # 将numpy数组转换为普通列表
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            elif isinstance(obj, dict):
                # 同时转换字典的键和值
                converted_dict = {}
                for k, v in obj.items():
                    # 转换键
                    if isinstance(k, (np.int32, np.int64)):
                        k = int(k)
                    elif isinstance(k, (np.float32, np.float64)):
                        k = float(k)
                    elif isinstance(k, np.ndarray):
                        k = str(k)  # 将数组键转为字符串
                    # 转换值
                    converted_dict[k] = convert_numpy(v)
                return converted_dict
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            else:
                return obj
        
        metrics_json = convert_numpy(metrics)
        
        # 保存到详细指标目录
        file_name = f'{strategy_name}_detailed_metrics.json'
        file_path = os.path.join(self.detailed_metrics_dir, file_name)
        
        with open(file_path, 'w') as f:
            json.dump(metrics_json, f, indent=4)
        
        logger.info(f"{strategy_name} 策略的详细指标已保存到 {file_path}")
    
    def _save_all_strategies_metrics(self, all_metrics: Dict[str, Dict[str, Any]]):
        """保存所有策略的综合指标。
        
        参数:
            all_metrics: 所有策略的指标字典
        """
        # 将numpy数组转换为普通列表
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            elif isinstance(obj, dict):
                # 同时转换字典的键和值
                converted_dict = {}
                for k, v in obj.items():
                    # 转换键
                    if isinstance(k, (np.int32, np.int64)):
                        k = int(k)
                    elif isinstance(k, (np.float32, np.float64)):
                        k = float(k)
                    elif isinstance(k, np.ndarray):
                        k = str(k)  # 将数组键转为字符串
                    # 转换值
                    converted_dict[k] = convert_numpy(v)
                return converted_dict
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            else:
                return obj
        
        metrics_json = convert_numpy(all_metrics)
        
        # 保存综合文件
        file_path = os.path.join(self.detailed_metrics_dir, 'all_strategies_metrics.json')
        
        with open(file_path, 'w') as f:
            json.dump(metrics_json, f, indent=4)
        
        logger.info(f"所有策略的综合指标已保存到 {file_path}")
        
        # 同时生成一个汇总CSV文件，方便查看
        import csv
        csv_path = os.path.join(self.detailed_metrics_dir, 'metrics_summary.csv')
        
        with open(csv_path, 'w', newline='') as csvfile:
            # 定义CSV列名
            fieldnames = ['strategy', 'episode', 'reward', 'gpu_allocation_rate', 
                         'pod_success_rate', 'steps', 'resource_imbalance', 
                         'skip_ratio', 'round_count', 'duration']
            
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            # 写入每个策略的每个episode数据
            for strategy_name, strategy_metrics in all_metrics.items():
                if 'episode_records' in strategy_metrics:
                    for record in strategy_metrics['episode_records']:
                        row = {
                            'strategy': strategy_name,
                            'episode': record['episode'],
                            'reward': record['reward'],
                            'gpu_allocation_rate': record['gpu_allocation_rate'],
                            'pod_success_rate': record['pod_success_rate'],
                            'steps': record['steps'],
                            'resource_imbalance': record['resource_imbalance'],
                            'skip_ratio': record['skip_ratio'],
                            'round_count': record['round_count'],
                            'duration': record.get('duration', 0)
                        }
                        writer.writerow(row)
        
        logger.info(f"指标汇总CSV已保存到 {csv_path}")
    
    def configure_replay(self, enable_replay: bool = False, replay_format: str = 'terminal'):
        """配置回放功能。
        
        参数:
            enable_replay: 是否启用回放
            replay_format: 回放格式，'terminal'或'web'
        """
        self.enable_replay = enable_replay
        self.replay_format = replay_format
        
        # 不要在这里清空回放文件列表，因为在compare模式下需要保持多个策略的回放文件
        # 在需要清空的地方显式清空
        if not hasattr(self, 'replay_files'):
            self.replay_files = []
        
        if self.enable_replay:
            # 创建回放目录
            self.replay_dir = os.path.join(self.output_dir, 'replays')
            os.makedirs(self.replay_dir, exist_ok=True)
            logger.info(f"已启用回放功能，格式: {replay_format}，回放文件将保存在: {self.replay_dir}")

    def visualize_replay(self):
        """可视化回放数据。"""
        if not self.enable_replay or not self.replay_files:
            logger.warning("没有回放数据可供可视化")
            return
        
        if self.replay_format == 'terminal':
            # 使用终端可视化
            for replay_file in self.replay_files[-1:]:  # 只显示最后一个回放
                logger.info(f"正在可视化回放: {replay_file}")
                try:
                    from visualization.replay_visualizer import TerminalVisualizer
                    visualizer = TerminalVisualizer(replay_file)
                    visualizer.start()
                except KeyboardInterrupt:
                    pass
                except ImportError as e:
                    logger.error(f"导入可视化模块错误: {str(e)}")
                    logger.info("尝试使用SimpleTerminalVisualizer替代...")
                    try:
                        from visualization.replay_visualizer import SimpleTerminalVisualizer
                        visualizer = SimpleTerminalVisualizer(replay_file)
                        visualizer.start()
                    except Exception as e:
                        logger.error(f"可视化错误: {str(e)}")
                except Exception as e:
                    logger.error(f"可视化错误: {str(e)}")
        
        elif self.replay_format == 'web':
            # 使用Web可视化
            try:
                from visualization.web_visualizer import WebVisualizer
                port = 8080
                visualizer = WebVisualizer(self.replay_dir, port)
                visualizer.start_server()
                
                if len(self.replay_files) > 0:
                    # 打开最后一个回放文件
                    visualizer.open_visualization(self.replay_files[-1])
                
                logger.info(f"Web可视化服务器已启动，请访问: http://localhost:{port}/")
                logger.info("按Ctrl+C终止服务器...")
                
                # 保持服务器运行，直到用户中断
                try:
                    while True:
                        time.sleep(1)
                except KeyboardInterrupt:
                    logger.info("用户中断，正在关闭服务器...")
                finally:
                    visualizer.stop_server()
                    
            except Exception as e:
                logger.error(f"Web可视化错误: {str(e)}")
        
        else:
            logger.error(f"不支持的回放格式: {self.replay_format}")

    def _handle_replay_selection(self, replay_files_by_strategy: Dict[str, List[str]]):
        """处理回放选择交互。
        
        参数:
            replay_files_by_strategy: 按策略分组的回放文件
        """
        # 展示可用的策略回放
        available_strategies = list(replay_files_by_strategy.keys())
        logger.info("\n可用的策略回放:")
        for i, strategy in enumerate(available_strategies):
            logger.info(f"{i+1}. {strategy}")
        
        while True:
            try:
                # 等待用户选择
                user_input = input("\n请选择要查看的策略回放 (输入策略编号或名称，多个策略用逗号分隔，输入'q'退出): ")
                
                if user_input.lower() == 'q':
                    break
                
                # 解析用户输入
                selected = []
                for item in user_input.split(','):
                    item = item.strip()
                    if item.isdigit() and 1 <= int(item) <= len(available_strategies):
                        selected.append(available_strategies[int(item) - 1])
                    elif item in available_strategies:
                        selected.append(item)
                    else:
                        logger.warning(f"无效的选择: {item}")
                
                if not selected:
                    logger.warning("没有选择有效的策略")
                    continue
                
                # 依次展示选中策略的回放
                for strategy in selected:
                    logger.info(f"\n正在展示 {strategy} 策略的回放...")
                    self.replay_files = replay_files_by_strategy[strategy]
                    self.visualize_replay()
            
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"处理输入时出错: {str(e)}")
                break

    def _save_evaluation_metrics(self, metrics: Dict[str, Any]):
        """保存评估指标。
        
        参数:
            metrics: 评估指标字典
        """
        # 将numpy数组转换为普通列表，以便JSON序列化
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            elif isinstance(obj, dict):
                # 同时转换字典的键和值
                converted_dict = {}
                for k, v in obj.items():
                    # 转换键
                    if isinstance(k, (np.int32, np.int64)):
                        k = int(k)
                    elif isinstance(k, (np.float32, np.float64)):
                        k = float(k)
                    elif isinstance(k, np.ndarray):
                        k = str(k)  # 将数组键转为字符串
                    # 转换值
                    converted_dict[k] = convert_numpy(v)
                return converted_dict
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            else:
                return obj
        
        metrics_json = convert_numpy(metrics)
        
        metrics_path = os.path.join(self.output_dir, 'evaluation_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics_json, f, indent=4)
            
        logger.info(f"评估指标已保存到 {metrics_path}")
    
    def _save_detailed_results(self, detailed_results: List[Dict[str, Any]]):
        """保存详细评估结果。
        
        参数:
            detailed_results: 详细结果列表
        """
        # 将numpy数组转换为普通列表，以便JSON序列化
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            elif isinstance(obj, dict):
                # 同时转换字典的键和值
                converted_dict = {}
                for k, v in obj.items():
                    # 转换键
                    if isinstance(k, (np.int32, np.int64)):
                        k = int(k)
                    elif isinstance(k, (np.float32, np.float64)):
                        k = float(k)
                    elif isinstance(k, np.ndarray):
                        k = str(k)  # 将数组键转为字符串
                    # 转换值
                    converted_dict[k] = convert_numpy(v)
                return converted_dict
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            else:
                return obj
        
        results_json = convert_numpy(detailed_results)
        
        # 保存详细结果
        detailed_path = os.path.join(self.detailed_dir, 'detailed_evaluation.json')
        with open(detailed_path, 'w') as f:
            json.dump(results_json, f, indent=4)
            
        logger.info(f"详细评估结果已保存到 {detailed_path}")