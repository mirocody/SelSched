"""Metrics collector for collecting various metrics during training and evaluation processes.

Path: simplified_scheduler/utils/metrics_collector.py
"""

import time
import json
import os
import torch
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime
import tracemalloc


class MetricsCollector:
    """Unified metrics collector for paper experiment data collection."""
    
    def __init__(self, experiment_name: str, output_dir: str = "experiments/metrics"):
        """Initialize metrics collector.
        
        Args:
            experiment_name: Experiment name
            output_dir: Output directory
        """
        self.experiment_name = experiment_name
        self.output_dir = output_dir
        self.start_time = datetime.now()
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize metrics storage
        self.metrics = {
            'training': [],          # Training process metrics
            'evaluation': {},        # Evaluation results
            'complexity': {},        # Computational complexity
            'metadata': {
                'experiment_name': experiment_name,
                'start_time': self.start_time.isoformat(),
                'config': {}
            }
        }
        
        # Buffer for smoothing
        self.episode_buffer = []
        
    def set_config(self, config: Dict[str, Any]):
        """Set experiment configuration."""
        self.metrics['metadata']['config'] = config
        
    def collect_episode_metrics(self, episode: int, info: Dict[str, Any]):
        """Collect metrics for each episode.
        
        Args:
            episode: Current episode
            info: Dictionary containing various metrics
        """
        episode_data = {
            'episode': episode,
            'timestamp': time.time() - self.start_time.timestamp(),
            # Core metrics
            'episode_reward': info.get('episode_reward', 0),
            'gpu_allocation_rate': info.get('gpu_allocation_rate', 0),
            'pod_success_rate': info.get('pod_success_rate', 0),
            'makespan': info.get('makespan', 0),
            # Resource utilization
            'cpu_utilization': info.get('cpu_utilization', 0),
            'memory_utilization': info.get('memory_utilization', 0),
            'resource_fragmentation': info.get('resource_fragmentation', 0),
            # Scheduling related
            'total_pods': info.get('total_pods', 0),
            'scheduled_pods': info.get('scheduled_pods', 0),
            'episode_steps': info.get('episode_steps', 0),
            'skip_ratio': info.get('skip_ratio', 0),  # Total skip ratio
            'strategic_skip_ratio': info.get('strategic_skip_ratio', 0),  # Strategic skip ratio
            'strategic_skip_count': info.get('strategic_skip_count', 0),
            'forced_skip_count': info.get('forced_skip_count', 0),
            'total_skip_count': info.get('total_skip_count', 0),
            'scheduling_rounds': info.get('scheduling_rounds', 1),
        }
        
        self.episode_buffer.append(episode_data)
        
        # Save every 100 episodes to avoid data loss
        if len(self.episode_buffer) >= 100:
            self._flush_episode_buffer()
            
    def collect_evaluation_metrics(self, method: str, scale: int, metrics: Dict[str, Any]):
        """Collect metrics in evaluation phase.
        
        Args:
            method: Method name
            scale: Node scale
            metrics: Evaluation metrics
        """
        key = f"{method}_{scale}nodes"
        self.metrics['evaluation'][key] = {
            'method': method,
            'scale': scale,
            'metrics': metrics,
            'timestamp': time.time() - self.start_time.timestamp()
        }
        
    def measure_attention_complexity(self, model, num_nodes_list: List[int], 
                                   attention_type: str = 'linear'):
        """Measure computational complexity of attention mechanism.
        
        Args:
            model: Model instance
            num_nodes_list: List of node numbers to test
            attention_type: Attention type
        """
        device = next(model.parameters()).device
        
        for num_nodes in num_nodes_list:
            try:
                # 创建虚拟输入
                dummy_pod = torch.randn(1, 3).to(device)  # Pod特征
                dummy_nodes = torch.randn(1, num_nodes, 9).to(device)  # 节点特征
                
                # Warm up
                for _ in range(5):
                    with torch.no_grad():
                        _ = model.get_action_probs(dummy_pod, dummy_nodes)
                
                # 时间测量
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                    
                start_time = time.perf_counter()
                
                # 运行多次取平均
                num_runs = 50
                for _ in range(num_runs):
                    with torch.no_grad():
                        _ = model.get_action_probs(dummy_pod, dummy_nodes)
                        
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                    
                end_time = time.perf_counter()
                avg_time = (end_time - start_time) / num_runs * 1000  # 转换为毫秒
                
                # 内存测量（简化版）
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                    with torch.no_grad():
                        _ = model.get_action_probs(dummy_pod, dummy_nodes)
                    peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
                else:
                    # CPU内存测量
                    tracemalloc.start()
                    with torch.no_grad():
                        _ = model.get_action_probs(dummy_pod, dummy_nodes)
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    peak_memory = peak / 1024 / 1024  # MB
                
                # 存储结果
                key = f"{attention_type}_{num_nodes}nodes"
                self.metrics['complexity'][key] = {
                    'attention_type': attention_type,
                    'num_nodes': num_nodes,
                    'forward_time_ms': avg_time,
                    'peak_memory_mb': peak_memory,
                    'device': str(device)
                }
                
            except Exception as e:
                print(f"Error measuring complexity for {num_nodes} nodes: {e}")
                self.metrics['complexity'][f"{attention_type}_{num_nodes}nodes"] = {
                    'error': str(e)
                }
                
    def add_training_summary(self, summary: Dict[str, Any]):
        """添加训练总结信息。"""
        self.metrics['training_summary'] = summary
        
    def _flush_episode_buffer(self):
        """将缓冲区中的数据写入到训练指标中。"""
        self.metrics['training'].extend(self.episode_buffer)
        self.episode_buffer = []
        
    def save_metrics(self, suffix: str = ""):
        """保存所有收集的指标。
        
        Args:
            suffix: 文件名后缀
        """
        # 确保所有缓冲数据都被保存
        if self.episode_buffer:
            self._flush_episode_buffer()
            
        # 添加结束时间
        self.metrics['metadata']['end_time'] = datetime.now().isoformat()
        self.metrics['metadata']['total_duration_hours'] = (
            datetime.now() - self.start_time).total_seconds() / 3600
        
        # 构建文件名
        timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
        filename = f"{self.experiment_name}_{timestamp}"
        if suffix:
            filename += f"_{suffix}"
        filename += ".json"
        
        filepath = os.path.join(self.output_dir, filename)
        
        # 保存JSON文件
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)
            
        print(f"Metrics saved to: {filepath}")
        return filepath
        
    def get_summary_stats(self) -> Dict[str, Any]:
        """获取训练过程的统计摘要。"""
        if not self.metrics['training']:
            return {}
            
        # 确保缓冲区数据被包含
        all_episodes = self.metrics['training'] + self.episode_buffer
        
        if not all_episodes:
            return {}
            
        # 计算统计信息
        gpu_rates = [ep['gpu_allocation_rate'] for ep in all_episodes]
        rewards = [ep['episode_reward'] for ep in all_episodes]
        
        # 计算最后100个episode的平均值
        last_100_gpu = np.mean(gpu_rates[-100:]) if len(gpu_rates) >= 100 else np.mean(gpu_rates)
        last_100_reward = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
        
        return {
            'total_episodes': len(all_episodes),
            'best_gpu_rate': max(gpu_rates) if gpu_rates else 0,
            'average_gpu_rate': np.mean(gpu_rates) if gpu_rates else 0,
            'last_100_avg_gpu_rate': last_100_gpu,
            'best_reward': max(rewards) if rewards else 0,
            'average_reward': np.mean(rewards) if rewards else 0,
            'last_100_avg_reward': last_100_reward,
            'convergence_episode': self._find_convergence_point(gpu_rates)
        }
        
    def _find_convergence_point(self, values: List[float], window: int = 100, 
                               threshold: float = 0.01) -> Optional[int]:
        """找到收敛点（值稳定的episode）。"""
        if len(values) < window * 2:
            return None
            
        for i in range(window, len(values) - window):
            window_values = values[i:i+window]
            if np.std(window_values) < threshold:
                return i
                
        return None