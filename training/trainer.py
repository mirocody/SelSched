"""Trainer class that manages the training process of reinforcement learning models, including enhanced visualization and logging functionality.

Path: simplified_scheduler/training/trainer.py
"""

import os
import pickle
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import logging
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from collections import deque

from environment import K8sSchedulerEnv
from models import PPOAgent
from entities.utils import calculate_resource_imbalance
from utils.metrics_collector import MetricsCollector


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ],
    encoding="utf-8"
)
logger = logging.getLogger("Trainer")


class Trainer:
    """Trainer class that manages the training process of reinforcement learning models.
    
    Attributes:
        env: Scheduling environment
        agent: PPO agent
        config: Configuration dictionary
        output_dir: Output directory
        device: Computing device
        episodes: Training episodes
        eval_interval: Evaluation interval
        save_interval: Save interval
        log_interval: Logging interval
    """
    
    def __init__(self, 
                 config: Dict[str, Any], 
                 output_dir: str,
                 device: torch.device,
                 episodes: Optional[int] = None,
                 debug_mode: bool = False):
        """Initialize trainer.
        
        Args:
            config: Configuration dictionary
            output_dir: Output directory
            device: Computing device
            episodes: Training episodes, if None use value from config
            debug_mode: Whether to enable debug mode
        """
        self.config = config
        self.output_dir = output_dir
        self.device = device
        self.debug_mode = debug_mode
        
        self.base_seed = config.get('seed', 42)
        logger.info(f"Trainer initialization: using base seed {self.base_seed}")
        # ======================================
        
        # Create environment
        self.env = K8sSchedulerEnv(config)
        
        # Create PPO agent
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
        use_attention = ppo_params.get('use_attention', True)  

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
            device=device
        )
        
        # Get training parameters
        training_params = config.get('training_params', {})
        self.episodes = episodes or training_params.get('episodes', 1000)
        self.eval_interval = training_params.get('eval_interval', 10)
        self.save_interval = training_params.get('save_interval', 100)
        self.log_interval = training_params.get('log_interval', 1)
        
        # Training metrics
        self.episode_rewards = []
        self.gpu_allocation_rates = []
        self.pod_success_rates = []
        self.actor_losses = []
        self.critic_losses = []
        self.entropies = []
        self.total_losses = []
        self.action_distributions = []  # New: action distribution recording
        self.resource_imbalance = []    # New: resource imbalance
        self.step_rewards = []          # New: per-step reward recording
        self.skip_actions = []          # New: skip action ratio
        self.episode_lengths = []       # New: episode length
        self.ppo_clip_fractions = []    # New: PPO clip ratio
        self.grad_norms = []            # New: gradient norm
        
        # Window average metrics (for smooth curves)
        self.window_size = 10
        self.reward_window = deque(maxlen=self.window_size)
        self.gpu_rate_window = deque(maxlen=self.window_size)
        self.pod_rate_window = deque(maxlen=self.window_size)
        
        # Best metrics recording
        self.best_reward = float('-inf')
        self.best_gpu_rate = 0.0
        self.best_pod_rate = 0.0
        
        # Create directory structure
        self.plots_dir = os.path.join(output_dir, 'plots')
        self.logs_dir = os.path.join(output_dir, 'logs')
        self.models_dir = os.path.join(output_dir, 'models')
        self.debug_dir = os.path.join(output_dir, 'debug')
        
        for directory in [self.plots_dir, self.logs_dir, self.models_dir, self.debug_dir]:
            os.makedirs(directory, exist_ok=True)
        
        # Initialize debug log
        if self.debug_mode:
            self.debug_log = open(os.path.join(self.logs_dir, 'debug_log.txt'), 'w')
            
        # Initialize metrics collector
        experiment_name = config.get('experiment_name', f'train_{len(self.env.cluster.nodes)}nodes')
        self.metrics_collector = MetricsCollector(experiment_name, self.logs_dir)
        self.metrics_collector.set_config(config)
        
        # Set whether to collect visualization data (turn off for paper experiments)
        self.enable_visualization = config.get('enable_visualization', False)
            
        logger.info(f"Trainer initialization completed, will train {self.episodes} episodes")
        logger.info(f"Device: {device}, PPO batch size: {batch_size}, learning rate: {lr_actor}/{lr_critic}")
        
    def train(self):
        """Execute complete training process.
        
        Returns:
            Dict[str, Any]: Training result metrics
        """
        logger.info(f"Starting training for {self.episodes} episodes...")
        start_time = time.time()

        # Record training start time
        training_start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Record configuration
        with open(os.path.join(self.output_dir, 'training_config.json'), 'w') as f:
            json.dump({
                'config': self._get_serializable_config(),
                'training_start': training_start_time,
                'episodes': self.episodes,
                'device': str(self.device)
            }, f, indent=4)

        for episode in range(1, self.episodes + 1):
            episode_start_time = time.time()
            
            # Train single episode
            episode_metrics = self._train_episode(episode)
            
            episode_duration = time.time() - episode_start_time
            
            # Record training metrics
            self.episode_rewards.append(episode_metrics['reward'])
            self.gpu_allocation_rates.append(episode_metrics['gpu_allocation_rate'])
            self.pod_success_rates.append(episode_metrics['pod_success_rate'])
            self.actor_losses.append(episode_metrics['actor_loss'])
            self.critic_losses.append(episode_metrics['critic_loss'])
            
            # Collect metrics to metrics collector
            self.metrics_collector.collect_episode_metrics(episode, episode_metrics)
            self.entropies.append(episode_metrics['entropy'])
            self.total_losses.append(episode_metrics['total_loss'])
            self.episode_lengths.append(episode_metrics['steps'])
            self.resource_imbalance.append(episode_metrics.get('resource_imbalance', 0))
            self.skip_actions.append(episode_metrics.get('skip_ratio', 0))
            
            # Update window average
            self.reward_window.append(episode_metrics['reward'])
            self.gpu_rate_window.append(episode_metrics['gpu_allocation_rate'])
            self.pod_rate_window.append(episode_metrics['pod_success_rate'])
            
            # Calculate window average values
            avg_reward = sum(self.reward_window) / len(self.reward_window)
            avg_gpu_rate = sum(self.gpu_rate_window) / len(self.gpu_rate_window)
            avg_pod_rate = sum(self.pod_rate_window) / len(self.pod_rate_window)
            
            # Print training information
            if episode % self.log_interval == 0:
                logger.info(
                    f"Ep {episode}/{self.episodes} | "
                    f"Reward: {episode_metrics['reward']:.2f} (avg {avg_reward:.2f}) | "
                    f"GPU rate: {episode_metrics['gpu_allocation_rate']:.2f} (avg {avg_gpu_rate:.2f}) | "
                    f"Pod rate: {episode_metrics['pod_success_rate']:.2f} (avg {avg_pod_rate:.2f}) | "
                    f"Actor loss: {episode_metrics['actor_loss']:.4f} | "
                    f"Steps: {episode_metrics['steps']} | "
                    f"Time: {episode_duration:.2f}s"
                )
            
            # Save best models (by different metrics)
            self._save_best_models(episode_metrics)
            
            # Periodically save model
            if episode % self.save_interval == 0:
                model_path = os.path.join(self.models_dir, f'model_episode_{episode}.pth')
                self.agent.save(model_path)
                logger.info(f"Save model checkpoint to {model_path}")
            
            # Plot training progress charts
            if episode % self.eval_interval == 0 or episode == self.episodes:
                self._plot_training_results()
                # Save latest training metrics
                self._save_training_metrics()
                
                # If in debug mode, record more detailed information
                if self.debug_mode:
                    self._debug_analyze_model(episode)
        
        # Training finished
        total_duration = time.time() - start_time
        
        # Save final model
        final_model_path = os.path.join(self.models_dir, 'final_model.pth')
        self.agent.save(final_model_path)
        logger.info(f"Save final model to {final_model_path}")
        
        # Save training metrics
        self._save_training_metrics()
        
        # Add training summary to metrics collector
        summary = {
            'best_reward': self.best_reward,
            'best_gpu_rate': self.best_gpu_rate,
            'best_pod_rate': self.best_pod_rate,
            'final_reward': self.episode_rewards[-1],
            'final_gpu_rate': self.gpu_allocation_rates[-1],
            'final_pod_rate': self.pod_success_rates[-1],
            'duration_mins': total_duration / 60,
            'summary_stats': self.metrics_collector.get_summary_stats()
        }
        self.metrics_collector.add_training_summary(summary)
        
        # 测量注意力复杂度（如果启用）
        if self.config.get('measure_complexity', False):
            logger.info("测量注意力机制计算复杂度...")
            complexity_scales = [10, 20, 30, 50, 75, 100]
            use_attention = self.config.get('ppo_params', {}).get('use_attention', True)
            attention_type = 'linear' if use_attention else 'standard'
            self.metrics_collector.measure_attention_complexity(
                self.agent.actor, complexity_scales, attention_type
            )
        
        # 保存所有收集的指标
        metrics_file = self.metrics_collector.save_metrics()
        logger.info(f"实验指标已保存到: {metrics_file}")
        
        # 可视化（如果启用）
        if self.enable_visualization:
            self._plot_final_results()
        
        training_time_mins = total_duration / 60
        logger.info(f"Training completed, took {training_time_mins:.2f} minutes in total.")
        logger.info(f"Best reward: {self.best_reward:.2f}, Best GPU allocation rate: {self.best_gpu_rate:.2f}, Best Pod success rate: {self.best_pod_rate:.2f}")
        
        if self.debug_mode:
            self.debug_log.close()
        
        return summary
    
    def _train_episode(self, episode_num: int) -> Dict[str, Any]:
        """Train single episode.
        
        Args:
            episode_num: Current episode number
            
        Returns:
            Dict[str, Any]: Dictionary containing episode metrics
        """
        episode_seed = self.base_seed + (episode_num - 1) * 1000

        state = self.env.reset(seed=episode_seed)
        
        # ========== Add Pod sequence verification print ==========
        if episode_num <= 5:  # Only print first 5 episodes
            print(f"\n{'='*60}")
            print(f"[Trainer] Episode {episode_num} Pod sequence information:")
            print(f"{'='*60}")
            
            # Print current round Pod queue
            if hasattr(self.env.cluster, 'current_round_queue'):
                pod_count = len(self.env.cluster.current_round_queue)
                print(f"Total Pod count: {pod_count}")
                
                # Print detailed information of first 10 Pods
                print(f"First 10 Pod sequence:")
                for i, pod in enumerate(self.env.cluster.current_round_queue[:10]):
                    print(f"  [{i}] {pod.name} - GPU:{pod.gpu_request}, CPU:{pod.cpu_request}, Mem:{pod.memory_request}")
                
                # Calculate and print Pod sequence 'fingerprint' (for quick comparison)
                pod_fingerprint = hash(tuple(
                    (pod.name, pod.gpu_request, pod.cpu_request, pod.memory_request) 
                    for pod in self.env.cluster.current_round_queue
                ))
                print(f"\nPod sequence fingerprint: {pod_fingerprint}")
            
            # Also print all Pods (not just current round)
            print(f"\nAll Pod list first 5:")
            for i, pod in enumerate(self.env.cluster.pods[:5]):
                print(f"  [{i}] {pod.name}")
            
            print(f"{'='*60}\n")
        # ========== Verification print end ==========        
        
        
        episode_reward = 0
        done = False
        step_count = 0
        
        # Temporarily record detailed data for current episode
        step_rewards = []
        actions_taken = []
        skip_count = 0  # Count selection of 'no scheduling'
        
        # Episode start time
        episode_start = time.time()
        
        # Detailed logging (if in debug mode)
        if self.debug_mode:
            episode_log_path = os.path.join(self.logs_dir, f'episode_{episode_num}_log.txt')
            episode_log = open(episode_log_path, 'w')
            episode_log.write(f"=== Episode {episode_num} ===\n\n")
        
        while not done:
            # Select action
            action, prob, value = self.agent.select_action(state)
            
            # Record action - specially track 'no scheduling' option
            actions_taken.append(action)
            if action == len(self.env.cluster.nodes):  # 'No scheduling' option
                skip_count += 1
            
            # Record debug information
            if self.debug_mode:
                current_pod_idx = self.env.cluster.current_pod_idx
                if current_pod_idx < len(self.env.cluster.pods):
                    current_pod = self.env.cluster.pods[current_pod_idx]
                    pod_info = f"Pod_{current_pod_idx}: GPU={current_pod.gpu_request}, CPU={current_pod.cpu_request}"
                else:
                    pod_info = "No Pod"
                
                action_str = f"Node_{action}" if action < len(self.env.cluster.nodes) else "No scheduling"
                episode_log.write(f"步骤 {step_count}: {pod_info}, 动作={action_str}, 概率={prob:.4f}\n")
                
                # Record valid actions
                valid_actions = np.where(state['action_mask'] > 0)[0]
                episode_log.write(f"Valid actions: {valid_actions}\n")
            
            # Execute action
            next_state, reward, done, info = self.env.step(action)
            
            # Record reward
            step_rewards.append(reward)
            
            # Debug recording
            if self.debug_mode:
                episode_log.write(f"Reward={reward:.4f}, Success={info.get('scheduled', False)}\n")
                if info.get('scheduled', False):
                    episode_log.write(f"Current GPU allocation rate: {info.get('gpu_allocation_rate', 0):.4f}\n")
                episode_log.write("\n")
            
            # Store experience
            self.agent.memory.store(
                state=state,
                action=action,
                action_mask=state['action_mask'],
                prob=prob,
                reward=reward,
                done=done,
                value=value
            )
            
            state = next_state
            episode_reward += reward
            step_count += 1
        
        # 记录回合结束状态
        if self.debug_mode:
            episode_log.write(f"\n=== Episode {episode_num} 总结 ===\n")
            episode_log.write(f"总奖励: {episode_reward:.4f}\n")
            episode_log.write(f"GPU分配率: {info['gpu_allocation_rate']:.4f}\n")
            episode_log.write(f"Pod成功率: {info['pod_success_rate']:.4f}\n")
            episode_log.write(f"步数: {step_count}\n")
            episode_log.write(f"跳过调度次数: {skip_count}/{step_count}\n")
            
            # 记录资源分配情况
            episode_log.write("\n节点资源使用情况:\n")
            for i, node in enumerate(self.env.cluster.nodes):
                usage = node.get_resource_usage_ratios()
                episode_log.write(f"节点 {i}: CPU={usage['cpu']:.2f}, 内存={usage['memory']:.2f}, GPU={usage['gpu']:.2f}\n")
            
            episode_log.close()
        
        # 计算回合指标
        skip_ratio = skip_count / step_count if step_count > 0 else 0
        
        # 获取详细的skip统计（从最终的info中）
        strategic_skip_count = info.get('strategic_skip_count', 0)
        forced_skip_count = info.get('forced_skip_count', 0)
        total_skip_count = info.get('total_skip_count', 0)
        
        # 计算策略性skip比率（排除被迫的skip）
        # 只有当有选择余地时的skip才计入策略性skip比率
        strategic_skip_ratio = strategic_skip_count / (step_count - forced_skip_count) if (step_count - forced_skip_count) > 0 else 0
        
        # 计算资源不平衡度
        resource_imbalance = calculate_resource_imbalance(self.env.cluster.nodes)
        
        # 更新模型
        update_info = self.agent.update()
        
        # 回合结束时间
        episode_duration = time.time() - episode_start
        
        # 扩展记录
        self.step_rewards.extend(step_rewards)
        
        # 记录动作分布
        action_counts = np.bincount(actions_taken, minlength=len(self.env.cluster.nodes)+1)
        action_dist = action_counts / action_counts.sum()  # 归一化
        self.action_distributions.append(action_dist)
        
        # 返回回合指标
        return {
            'reward': episode_reward,
            'episode_reward': episode_reward,  # 兼容metrics collector
            'gpu_allocation_rate': info['gpu_allocation_rate'],
            'pod_success_rate': info['pod_success_rate'],
            'makespan': info.get('makespan', 0),
            'cpu_utilization': info.get('cpu_utilization', 0),
            'memory_utilization': info.get('memory_utilization', 0),
            'resource_fragmentation': resource_imbalance,
            'total_pods': info.get('total_pods', len(self.env.cluster.pods)),
            'scheduled_pods': info.get('scheduled_pods', len(self.env.cluster.scheduled_pods)),
            'steps': step_count,
            'episode_steps': step_count,  # 兼容metrics collector
            'duration': episode_duration,
            'actor_loss': update_info['actor_loss'],
            'critic_loss': update_info['critic_loss'],
            'entropy': update_info['entropy'],
            'total_loss': update_info['total_loss'],
            'skip_ratio': skip_ratio,  # 总的skip比率（包含所有skip）
            'strategic_skip_ratio': strategic_skip_ratio,  # 策略性skip比率（排除被迫skip）
            'strategic_skip_count': strategic_skip_count,
            'forced_skip_count': forced_skip_count,
            'total_skip_count': total_skip_count,
            'scheduling_rounds': info.get('round_count', 1),  # 使用正确的字段名
            'resource_imbalance': resource_imbalance
        }
    
    def _save_best_models(self, metrics: Dict[str, Any]):
        """根据不同指标保存最佳模型。
        
        参数:
            metrics: 回合指标
        """
        # 按奖励保存最佳模型
        if metrics['reward'] > self.best_reward:
            self.best_reward = metrics['reward']
            self.agent.save(os.path.join(self.output_dir, 'best_reward_model.pth')) # output的初始目录也保存最佳模型方便使用
            self.agent.save(os.path.join(self.models_dir, 'best_reward_model.pth'))
            logger.info(f"保存新的最佳奖励模型: {self.best_reward:.2f}")
        
        # 按GPU分配率保存最佳模型
        if metrics['gpu_allocation_rate'] > self.best_gpu_rate:
            self.best_gpu_rate = metrics['gpu_allocation_rate']
            self.agent.save(os.path.join(self.models_dir, 'best_gpu_rate_model.pth'))
            logger.info(f"保存新的最佳GPU分配率模型: {self.best_gpu_rate:.2f}")
        
        # 按Pod成功率保存最佳模型
        if metrics['pod_success_rate'] > self.best_pod_rate:
            self.best_pod_rate = metrics['pod_success_rate']
            self.agent.save(os.path.join(self.models_dir, 'best_pod_rate_model.pth'))
            logger.info(f"保存新的最佳Pod成功率模型: {self.best_pod_rate:.2f}")
    
    def _plot_training_results(self):
        """绘制训练进程指标图表。"""
        episodes = list(range(1, len(self.episode_rewards) + 1))
        
        # 设置seaborn样式
        sns.set(style="darkgrid")
        
        # 1. 绘制奖励曲线（包括移动平均线）
        plt.figure(figsize=(10, 6))
        plt.plot(episodes, self.episode_rewards, alpha=0.7, label='Reward each episode')
        
        # 添加移动平均线
        if len(episodes) >= self.window_size:
            moving_avg = [np.mean(self.episode_rewards[max(0, i-self.window_size):i]) 
                         for i in range(1, len(episodes)+1)]
            plt.plot(episodes, moving_avg, 'r', linewidth=2, label=f'{self.window_size} episode moving avg')
        
        plt.axhline(y=self.best_reward, color='g', linestyle='--', alpha=0.7, label=f'Best Reward: {self.best_reward:.2f}')
        plt.title('Training Reward Curve')
        plt.xlabel('Episodes')
        plt.ylabel('Culmulated Reward')
        plt.legend()
        plt.savefig(os.path.join(self.plots_dir, 'reward_curve.png'))
        plt.close()
        
        # 2. 绘制GPU分配率和Pod成功率图
        plt.figure(figsize=(10, 6))
        plt.plot(episodes, self.gpu_allocation_rates, label='GPU Allocation Rate')
        plt.plot(episodes, self.pod_success_rates, label='Pod Success Rate')
        plt.axhline(y=self.best_gpu_rate, color='r', linestyle='--', alpha=0.7, label=f'Best GPU Allocation Rate: {self.best_gpu_rate:.2f}')
        plt.axhline(y=self.best_pod_rate, color='g', linestyle='--', alpha=0.7, label=f'Best Pod Success Rate: {self.best_pod_rate:.2f}')
        plt.title('Resource Allocation Rates')
        plt.xlabel('Episodes')
        plt.ylabel('Allocation Rate')
        plt.legend()
        plt.savefig(os.path.join(self.plots_dir, 'allocation_rates.png'))
        plt.close()
        
        # 3. 绘制损失和熵图
        plt.figure(figsize=(12, 10))
        
        plt.subplot(3, 1, 1)
        plt.plot(episodes, self.actor_losses)
        plt.title('Actor Loss')
        plt.xlabel('Episodes')
        plt.ylabel('Loss Value')
        
        plt.subplot(3, 1, 2)
        plt.plot(episodes, self.critic_losses)
        plt.title('Critic Loss')
        plt.xlabel('Episodes')
        plt.ylabel('Loss Value')
        
        plt.subplot(3, 1, 3)
        plt.plot(episodes, self.entropies)
        plt.title('Entropy')
        plt.xlabel('Episodes')
        plt.ylabel('Entropy Value')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'training_losses.png'))
        plt.close()
        
        # 4. 绘制资源不平衡度
        if self.resource_imbalance:
            plt.figure(figsize=(10, 6))
            plt.plot(episodes, self.resource_imbalance)
            plt.title('Resource Imbalance')
            plt.xlabel('Episodes')
            plt.ylabel('Imbalance Value')
            plt.savefig(os.path.join(self.plots_dir, 'resource_imbalance.png'))
            plt.close()
        
        # 5. 绘制跳过操作比例
        if self.skip_actions:
            plt.figure(figsize=(10, 6))
            plt.plot(episodes, self.skip_actions)
            plt.title('Skip Action Ratio')
            plt.xlabel('Episodes')
            plt.ylabel('Skip Ratio')
            plt.savefig(os.path.join(self.plots_dir, 'skip_ratio.png'))
            plt.close()
        
        # 6. 绘制回合长度
        plt.figure(figsize=(10, 6))
        plt.plot(episodes, self.episode_lengths)
        plt.title('Episode Lengths')
        plt.xlabel('Episodes')
        plt.ylabel('Steps')
        plt.savefig(os.path.join(self.plots_dir, 'episode_lengths.png'))
        plt.close()
        
        # 7. 绘制最近一个回合的动作分布
        if self.action_distributions:
            plt.figure(figsize=(12, 6))
            labels = [f'Node{i}' for i in range(len(self.action_distributions[-1])-1)] + ['Skip Action']
            plt.bar(labels, self.action_distributions[-1])
            plt.title('Action Distribution (Last Episode)')
            plt.xlabel('Action')
            plt.ylabel('Distribution')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_dir, 'action_distribution.png'))
            plt.close()
            
            # 如果回合数足够多，绘制动作分布热图
            if len(self.action_distributions) > 5:
                # 收集最近N个回合的动作分布
                last_n = min(20, len(self.action_distributions))
                recent_dists = np.array(self.action_distributions[-last_n:])
                
                plt.figure(figsize=(10, 8))
                sns.heatmap(recent_dists, cmap='viridis', 
                           xticklabels=labels,
                           yticklabels=list(range(len(episodes)-last_n+1, len(episodes)+1)))
                plt.title(f'Recent{last_n} Action Distribution Heatmap')
                plt.xlabel('Action')
                plt.ylabel('Episodes')
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, 'action_distribution_evolution.png'))
                plt.close()
    
    def _plot_final_results(self):
        """绘制最终的训练结果图表。"""
        # 1. 绘制训练总体收敛图（把所有主要指标放在一起）
        episodes = list(range(1, len(self.episode_rewards) + 1))
        
        # 规范化指标到0-1范围，便于在同一图上比较
        def normalize(values):
            min_val = min(values)
            max_val = max(values)
            if max_val == min_val:
                return [0.5] * len(values)
            return [(v - min_val) / (max_val - min_val) for v in values]
        
        norm_rewards = normalize(self.episode_rewards)
        norm_gpu_rates = self.gpu_allocation_rates  # 已经是0-1范围
        norm_pod_rates = self.pod_success_rates     # 已经是0-1范围
        
        plt.figure(figsize=(12, 8))
        plt.plot(episodes, norm_rewards, label='normalized rewards')
        plt.plot(episodes, norm_gpu_rates, label='GPU allocation rate')
        plt.plot(episodes, norm_pod_rates, label='Pod success rate')
        
        # 如果有足够的数据，添加平滑曲线
        if len(episodes) >= 30:
            window = 30
            smooth_rewards = [np.mean(norm_rewards[max(0, i-window):i]) for i in range(1, len(episodes)+1)]
            plt.plot(episodes, smooth_rewards, 'r--', linewidth=2, label=f'{window}episode moving avg')
        
        plt.title('Training Convergence Overview')
        plt.xlabel('Episodes')
        plt.ylabel('Normalized Value')
        plt.legend()
        plt.savefig(os.path.join(self.plots_dir, 'convergence_overview.png'))
        plt.close()
        
        # 2. 绘制损失收敛对比图
        plt.figure(figsize=(12, 6))
        norm_actor_loss = normalize(self.actor_losses)
        norm_critic_loss = normalize(self.critic_losses)
        
        plt.plot(episodes, norm_actor_loss, label='normalized actor loss')
        plt.plot(episodes, norm_critic_loss, label='normalized critic loss')
        plt.plot(episodes, self.entropies, label='entropy')
        
        plt.title('Loss Convergence')
        plt.xlabel('Episodes')
        plt.ylabel('Normalized Value')
        plt.legend()
        plt.savefig(os.path.join(self.plots_dir, 'loss_convergence.png'))
        plt.close()
        
        # 3. 绘制回合分布统计图
        plt.figure(figsize=(15, 10))
        
        # 3.1 奖励分布
        plt.subplot(2, 2, 1)
        sns.histplot(self.episode_rewards, kde=True)
        plt.axvline(x=self.best_reward, color='r', linestyle='--', label=f'Best: {self.best_reward:.2f}')
        plt.axvline(x=np.mean(self.episode_rewards), color='g', linestyle='--', 
                   label=f'Average: {np.mean(self.episode_rewards):.2f}')
        plt.title('Reward Distribution')
        plt.legend()
        
        # 3.2 GPU分配率分布
        plt.subplot(2, 2, 2)
        sns.histplot(self.gpu_allocation_rates, kde=True)
        plt.axvline(x=self.best_gpu_rate, color='r', linestyle='--', label=f'Best: {self.best_gpu_rate:.2f}')
        plt.axvline(x=np.mean(self.gpu_allocation_rates), color='g', linestyle='--', 
                   label=f'Average: {np.mean(self.gpu_allocation_rates):.2f}')
        plt.title('GPU Allocation Rate Distribution')
        plt.legend()
        
        # 3.3 Pod成功率分布
        plt.subplot(2, 2, 3)
        sns.histplot(self.pod_success_rates, kde=True)
        plt.axvline(x=self.best_pod_rate, color='r', linestyle='--', label=f'Best: {self.best_pod_rate:.2f}')
        plt.axvline(x=np.mean(self.pod_success_rates), color='g', linestyle='--', 
                   label=f'Average: {np.mean(self.pod_success_rates):.2f}')
        plt.title('Pod Success Rate Distribution')
        plt.legend()
        
        # 3.4 回合长度分布
        plt.subplot(2, 2, 4)
        sns.histplot(self.episode_lengths, kde=True)
        plt.axvline(x=np.mean(self.episode_lengths), color='g', linestyle='--', 
                   label=f'Average: {np.mean(self.episode_lengths):.2f}')
        plt.title('Episode Length Distribution')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'final_distributions.png'))
        plt.close()
        
        # 4. 绘制箱线图对比最后N个回合和全部回合
        if len(episodes) >= 50:
            plt.figure(figsize=(15, 6))
            
            # 准备数据
            all_data = {
                'Reward': self.episode_rewards,
                'GPU Allocation Rate': self.gpu_allocation_rates,
                'Pod Success Rate': self.pod_success_rates
            }
            
            last_50_data = {
                'Reward(Last 50 Episodes)': self.episode_rewards[-50:],
                'GPU Allocation Rate(Last 50 Episodes)': self.gpu_allocation_rates[-50:],
                'Pod Success Rate(Last 50 Episodes)': self.pod_success_rates[-50:]
            }
            
            # 合并数据
            all_metrics = []
            all_values = []
            for metric, values in {**all_data, **last_50_data}.items():
                all_metrics.extend([metric] * len(values))
                all_values.extend(values)
            
            # 创建数据框
            import pandas as pd
            df = pd.DataFrame({
                'Metric': all_metrics,
                'Value': all_values
            })
            
            # 绘制箱线图
            sns.boxplot(x='Metric', y='Value', data=df)
            plt.title('Performance Metrics Comparison:All Episodes vs Last 50 Episodes')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_dir, 'metrics_comparison_boxplot.png'))
            plt.close()
    
    def _save_training_metrics(self):
        """保存训练指标到JSON文件。"""
        metrics = {
            'episode_rewards': self.episode_rewards,
            'gpu_allocation_rates': self.gpu_allocation_rates,
            'pod_success_rates': self.pod_success_rates,
            'actor_losses': self.actor_losses,
            'critic_losses': self.critic_losses,
            'entropies': self.entropies,
            'total_losses': self.total_losses,
            'episode_lengths': self.episode_lengths,
            'resource_imbalance': self.resource_imbalance,
            'skip_actions': self.skip_actions,
            'best_metrics': {
                'reward': self.best_reward,
                'gpu_rate': self.best_gpu_rate,
                'pod_rate': self.best_pod_rate
            },
            'config_summary': {
                'nodes': len(self.env.cluster.nodes),
                'pods': len(self.env.cluster.pods),
                'episodes': self.episodes
            }
        }
        
        # 将numpy数组和列表转换为普通列表，以便JSON序列化
        def convert_arrays(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, list):
                return [convert_arrays(item) for item in obj]
            elif isinstance(obj, dict):
                return {k: convert_arrays(v) for k, v in obj.items()}
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            else:
                return obj
        
        metrics_json = convert_arrays(metrics)
        
        with open(os.path.join(self.output_dir, 'training_metrics.json'), 'w') as f:
            json.dump(metrics_json, f, indent=4)
        
        logger.info(f"保存训练指标到 {os.path.join(self.output_dir, 'training_metrics.json')}")
    
    def _debug_analyze_model(self, episode: int):
        """分析模型状态，用于调试。
        
        参数:
            episode: 当前回合数
        """
        if not self.debug_mode:
            return
        
        try:
            # 记录参数统计数据
            actor_params = list(self.agent.actor.parameters())
            critic_params = list(self.agent.critic.parameters())
            
            self.debug_log.write(f"\n=== Episode {episode} 模型分析 ===\n")
            
            # 参数范围
            actor_weights = torch.cat([p.data.view(-1) for p in actor_params])
            critic_weights = torch.cat([p.data.view(-1) for p in critic_params])
            
            actor_stats = {
                'mean': actor_weights.mean().item(),
                'std': actor_weights.std().item(),
                'min': actor_weights.min().item(),
                'max': actor_weights.max().item()
            }
            
            critic_stats = {
                'mean': critic_weights.mean().item(),
                'std': critic_weights.std().item(),
                'min': critic_weights.min().item(),
                'max': critic_weights.max().item()
            }
            
            self.debug_log.write(f"Actor参数统计: {actor_stats}\n")
            self.debug_log.write(f"Critic参数统计: {critic_stats}\n")
            
            # 梯度统计（如果可用）
            if hasattr(actor_params[0], 'grad') and actor_params[0].grad is not None:
                actor_grads = torch.cat([p.grad.view(-1) for p in actor_params if p.grad is not None])
                actor_grad_stats = {
                    'mean': actor_grads.mean().item(),
                    'std': actor_grads.std().item(),
                    'min': actor_grads.min().item(),
                    'max': actor_grads.max().item(),
                    'norm': torch.norm(actor_grads).item()
                }
                self.debug_log.write(f"Actor梯度统计: {actor_grad_stats}\n")
                
                # 记录梯度范数
                self.grad_norms.append(actor_grad_stats['norm'])
            
            # 如果有PPO裁剪数据，记录裁剪比例
            if hasattr(self.agent, 'clip_fraction'):
                self.ppo_clip_fractions.append(self.agent.clip_fraction)
                self.debug_log.write(f"PPO裁剪比例: {self.agent.clip_fraction:.4f}\n")
            
            self.debug_log.flush()
            
            # 保存模型参数分布图
            if episode % 50 == 0:  # 每50回合一次，避免生成太多图
                plt.figure(figsize=(12, 6))
                
                plt.subplot(1, 2, 1)
                sns.histplot(actor_weights.cpu().numpy(), kde=True)
                plt.title(f'Episode {episode} - Actor weights distribution')
                
                plt.subplot(1, 2, 2)
                sns.histplot(critic_weights.cpu().numpy(), kde=True)
                plt.title(f'Episode {episode} - Critic weights distribution')
                
                plt.tight_layout()
                plt.savefig(os.path.join(self.debug_dir, f'model_params_dist_ep{episode}.png'))
                plt.close()
        except Exception as e:
            logger.error(f"调试分析失败: {str(e)}")
    
    def _get_serializable_config(self) -> Dict[str, Any]:
        """获取可序列化的配置字典。
        
        返回:
            Dict[str, Any]: 可序列化的配置字典
        """
        # 深拷贝配置，避免修改原配置
        config_copy = {}
        
        # 转换不可序列化的类型
        def make_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, list):
                return [make_serializable(item) for item in obj]
            elif isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif hasattr(obj, '__dict__'):
                return str(obj)  # 对于复杂对象，只保存字符串表示
            else:
                return obj
        
        return make_serializable(self.config)
    
    def load_model(self, model_path: str):
        """加载预训练模型。
        
        参数:
            model_path: 模型路径
        """
        self.agent.load(model_path)
        logger.info(f"加载模型：{model_path}")
    
    def save_model(self, model_path: str):
        """保存当前模型。
        
        参数:
            model_path: 保存路径
        """
        self.agent.save(model_path)
        logger.info(f"保存模型到：{model_path}")