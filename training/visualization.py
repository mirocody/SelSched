"""Visualization function collection, separated from evaluator.py.

Path: simplified_scheduler/training/visualization.py
"""

import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Any, Optional
from collections import defaultdict
import os

# 配置日志
logger = logging.getLogger("Visualization")

class SchedulerVisualization:
    """Scheduler visualization class, containing various visualization functions."""
    
    def __init__(self, output_dir: str):
        """Initialize visualizer.
        
        Args:
            output_dir: Output directory
        """
        self.output_dir = output_dir
        self.plots_dir = os.path.join(output_dir, 'plots')
        os.makedirs(self.plots_dir, exist_ok=True)
        
        # 设置seaborn样式
        sns.set_theme(style="darkgrid")
    
    def plot_evaluation_results(self, metrics: Dict[str, Any], detailed_results: Optional[List[Dict[str, Any]]] = None):
        """绘制评估结果图表。
        
        参数:
            metrics: 评估指标字典
            detailed_results: 详细结果列表
        """
        # 1. 绘制分布图
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 3, 1)
        sns.histplot(metrics['rewards'], kde=True)
        plt.axvline(metrics['averages']['reward'], color='r', linestyle='dashed', linewidth=2, 
                   label=f"Average: {metrics['averages']['reward']:.2f}")
        plt.title('Reward Distribution')
        plt.xlabel('Rewards')
        plt.legend()
        
        plt.subplot(2, 3, 2)
        sns.histplot(metrics['gpu_allocation_rates'], kde=True)
        plt.axvline(metrics['averages']['gpu_allocation_rate'], color='r', linestyle='dashed', linewidth=2,
                   label=f"Average: {metrics['averages']['gpu_allocation_rate']:.2f}")
        plt.title('GPU Allocation Rate Distribution')
        plt.xlabel('GPU Allocation Rate')
        plt.legend()
        
        plt.subplot(2, 3, 3)
        sns.histplot(metrics['pod_success_rates'], kde=True)
        plt.axvline(metrics['averages']['pod_success_rate'], color='r', linestyle='dashed', linewidth=2,
                   label=f"Average: {metrics['averages']['pod_success_rate']:.2f}")
        plt.title('Pod Success Rate Distribution')
        plt.xlabel('Pod Success Rate')
        plt.legend()
        
        plt.subplot(2, 3, 4)
        sns.histplot(metrics['steps'], kde=True)
        plt.axvline(metrics['averages']['steps'], color='r', linestyle='dashed', linewidth=2,
                   label=f"Average: {metrics['averages']['steps']:.2f}")
        plt.title('Episode Steps Distribution')
        plt.xlabel('Steps')
        plt.legend()
        
        plt.subplot(2, 3, 5)
        sns.histplot(metrics['resource_imbalance'], kde=True)
        plt.axvline(metrics['averages']['resource_imbalance'], color='r', linestyle='dashed', linewidth=2,
                   label=f"Average: {metrics['averages']['resource_imbalance']:.2f}")
        plt.title('Resource Imbalance Distribution')
        plt.xlabel('Resource Imbalance')
        plt.legend()
        
        plt.subplot(2, 3, 6)
        sns.histplot(metrics['skip_ratios'], kde=True)
        plt.axvline(metrics['averages']['skip_ratio'], color='r', linestyle='dashed', linewidth=2,
                   label=f"Average: {metrics['averages']['skip_ratio']:.2f}")
        plt.title('Ratio of Skip Actions Distribution')
        plt.xlabel('Ratio of Skip Actions')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'evaluation_distributions.png'))
        plt.close()
        
        # 2. 绘制平均指标柱状图
        metric_names = ['reward', 'gpu_allocation_rate', 'pod_success_rate', 
                      'resource_imbalance', 'skip_ratio']
        metric_labels = ['Reward', 'GPU Allocation Rate', 'Pod Success Rate', 'Resource Imbalance', 'Skip Ratio']
        values = [metrics['averages'][m] for m in metric_names]
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(metric_labels, values, alpha=0.7)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.2f}', ha='center', va='bottom')
        
        plt.title('Average Evaluation Metrics')
        plt.ylabel('Value')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(self.plots_dir, 'evaluation_averages.png'))
        plt.close()
        
        # 3. 如果有节点使用情况，绘制节点资源使用热图
        if 'node_usage' in metrics:
            self._plot_node_resource_heatmap(metrics['node_usage'])
        
        # 4. 如果有详细结果，生成更多高级可视化
        if detailed_results:
            self._plot_detailed_results(detailed_results)
    
    def _plot_node_resource_heatmap(self, node_usage: List[Dict[str, float]]):
        """绘制节点资源使用热图。
        
        参数:
            node_usage: 节点使用情况列表
        """
        node_count = len(node_usage)
        
        # 准备热图数据
        node_data = {
            'CPU Usage': [node['cpu'] for node in node_usage],
            'Memory Usage': [node['memory'] for node in node_usage],
            'GPU Usage': [node['gpu'] for node in node_usage]
        }
        
        # 转换为热图格式
        heatmap_data = []
        for resource, values in node_data.items():
            for i, value in enumerate(values):
                heatmap_data.append({
                    'Node': f'Node{i}',
                    'Resource': resource,
                    'Usage': value
                })
        
        df = pd.DataFrame(heatmap_data)
        pivot_table = df.pivot(index='Node', columns='Resource', values='Usage')
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(pivot_table, annot=True, cmap='YlGnBu', vmin=0, vmax=1, fmt='.2f')
        plt.title('Node Resource Usage Heatmap')
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'node_resource_usage.png'))
        plt.close()
    
    def _plot_detailed_results(self, detailed_results: List[Dict[str, Any]]):
        """绘制详细结果图表。
        
        参数:
            detailed_results: 详细结果列表
        """
        # 4.1 绘制资源分配演变图（第一个episode为例）
        if detailed_results and detailed_results[0]['step_data']:
            first_episode = detailed_results[0]
            step_data = first_episode['step_data']
            
            # 提取GPU分配率随时间的变化
            steps = [d['step'] for d in step_data]
            gpu_rates = [d.get('gpu_allocation_rate', 0) for d in step_data]
            
            plt.figure(figsize=(10, 6))
            plt.plot(steps, gpu_rates, marker='o')
            plt.title('GPU Allocation Rate Evolution (Episode 1)')
            plt.xlabel('Steps')
            plt.ylabel('GPU Allocation Rate')
            plt.grid(True)
            plt.savefig(os.path.join(self.plots_dir, 'gpu_rate_evolution.png'))
            plt.close()
            
            # 4.2 绘制动作分布（所有episodes的平均）
            all_action_dists = []
            for result in detailed_results:
                if 'final_state' in result and 'action_distribution' in result['final_state']:
                    action_dist = result['final_state']['action_distribution']
                    # 转换键为整数
                    int_dist = {int(k): v for k, v in action_dist.items()}
                    all_action_dists.append(int_dist)
            
            if all_action_dists:
                # 合并所有回合的动作分布
                combined_dist = defaultdict(float)
                for dist in all_action_dists:
                    for action, freq in dist.items():
                        combined_dist[action] += freq / len(all_action_dists)
                
                # 排序动作
                sorted_actions = sorted(combined_dist.keys())
                action_labels = [f'Node{a}' if a < max(sorted_actions) else 'Skip' 
                               for a in sorted_actions]
                action_freqs = [combined_dist[a] for a in sorted_actions]
                
                plt.figure(figsize=(12, 6))
                plt.bar(action_labels, action_freqs)
                plt.title('Average Action Distribution')
                plt.xlabel('Actions')
                plt.ylabel('Frequency')
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, 'average_action_distribution.png'))
                plt.close()
                
            # 4.3 绘制节点资源使用随时间的变化（第一个episode为例）
            if 'node_usage' in step_data[0]:
                self._plot_resource_evolution(step_data, steps)
    
    def _plot_resource_evolution(self, step_data: List[Dict[str, Any]], steps: List[int]):
        """绘制资源使用演化图。
        
        参数:
            step_data: 步骤数据
            steps: 步骤列表
        """
        # 为简化图表，选择展示前3个节点（如果有）
        node_indices = list(range(min(3, len(step_data[0]['node_usage']))))
        
        # CPU使用率
        plt.figure(figsize=(10, 6))
        for node_idx in node_indices:
            cpu_usage = [step['node_usage'][node_idx]['cpu_usage'] for step in step_data]
            plt.plot(steps, cpu_usage, label=f'Node{node_idx}')
        plt.title('CPU Usage Evolution (Episode 1)')
        plt.xlabel('Steps')
        plt.ylabel('CPU Usage')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(self.plots_dir, 'cpu_usage_evolution.png'))
        plt.close()
        
        # GPU使用率
        plt.figure(figsize=(10, 6))
        for node_idx in node_indices:
            gpu_usage = [step['node_usage'][node_idx]['gpu_usage'] for step in step_data]
            plt.plot(steps, gpu_usage, label=f'Node{node_idx}')
        plt.title('GPU Usage Evolution (Episode 1)')
        plt.xlabel('Steps')
        plt.ylabel('GPU Usage')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(self.plots_dir, 'gpu_usage_evolution.png'))
        plt.close()
    
    def plot_comparison_results(self, results: Dict[str, Dict[str, Any]]):
        """绘制比较结果图表。
        
        参数:
            results: 比较结果字典
        """
        methods = list(results.keys())
        
        # 1. 绘制主要指标比较图
        metrics = ['reward', 'gpu_allocation_rate', 'pod_success_rate', 'resource_imbalance', 'skip_ratio']
        metric_names = ['Reward', 'GPU Allocation Rate', 'Pod Success Rate', 'Resource Imbalance', 'Skip Ratio']
        
        plt.figure(figsize=(16, 10))
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            plt.subplot(2, 3, i+1)
            values = [results[method][metric] for method in methods]
            colors = ['green' if method == 'RL' else 'blue' for method in methods]
            bars = plt.bar(methods, values, color=colors, alpha=0.7)
            
            # 添加数值标签
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.2f}', ha='center', va='bottom')
            
            plt.title(name)
            if metric != 'reward':  # 对于非奖励指标，设置y轴范围
                plt.ylim(0, max(max(values) * 1.2, 1.0))
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'baseline_comparison.png'))
        plt.close()
        
        # 2. 绘制性能提升百分比图
        if 'RL' in results:
            self._plot_performance_improvement(results, methods, metrics, metric_names)
    
    def _plot_performance_improvement(self, results: Dict[str, Dict[str, Any]], 
                                    methods: List[str], metrics: List[str], 
                                    metric_names: List[str]):
        """绘制性能提升图表。
        
        参数:
            results: 结果字典
            methods: 方法列表
            metrics: 指标列表
            metric_names: 指标名称列表
        """
        plt.figure(figsize=(12, 8))
        
        # 计算相对于其他方法的性能提升百分比
        improvements = {}
        improvement_data = []
        
        for method in [m for m in methods if m != 'RL']:
            improvements[method] = {}
            for metric in metrics:
                # 跳过不平衡度和不调度比例（对这些指标，较低值更好）
                if metric in ['resource_imbalance', 'skip_ratio']:
                    if results[method][metric] == 0:
                        imp = 0
                    else:
                        # 计算改进百分比（负值表示减少）
                        imp = -((results['RL'][metric] - results[method][metric]) / results[method][metric] * 100)
                else:
                    # 避免除以零
                    if results[method][metric] == 0:
                        imp = 0
                    else:
                        # 计算RL相对于基准方法的性能提升百分比
                        imp = (results['RL'][metric] - results[method][metric]) / results[method][metric] * 100
                
                improvements[method][metric] = imp
                improvement_data.append({
                    'Method': f'vs {method}',
                    'Metric': metric_names[metrics.index(metric)],
                    'Improvement': imp
                })
        
        # 使用pandas和seaborn创建分组柱状图
        df = pd.DataFrame(improvement_data)
        
        # 绘制分组柱状图
        ax = sns.barplot(x='Metric', y='Improvement', hue='Method', data=df)
        
        # 添加水平线表示0%改进
        plt.axhline(y=0, color='r', linestyle='-', alpha=0.3)
        
        # 添加数值标签
        for p in ax.patches:
            ax.annotate(f'{p.get_height():.1f}%', 
                       (p.get_x() + p.get_width() / 2., p.get_height()),
                       ha = 'center', va = 'bottom',
                       xytext = (0, 5), textcoords = 'offset points')
        
        plt.title('RL Performance Improvement vs Baselines')
        plt.xlabel('Metric')
        plt.ylabel('Improvement (%)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(self.plots_dir, 'performance_improvement.png'))
        plt.close()
    
    def plot_detailed_comparison(self, baseline_results: Dict[str, List[Dict[str, Any]]]):
        """绘制详细比较图表。
        
        参数:
            baseline_results: 基准方法的详细结果
        """
        # 仅在有详细结果时执行
        if not baseline_results:
            return
        
        # 1. 绘制GPU分配率随时间演变的比较（取第一个回合）
        try:
            self._plot_gpu_evolution_comparison(baseline_results)
        except Exception as e:
            logger.warning(f"绘制GPU分配率演变比较图失败: {str(e)}")
        
        # 2. 资源不平衡度比较
        try:
            self._plot_imbalance_comparison(baseline_results)
        except Exception as e:
            logger.warning(f"绘制资源不平衡度比较图失败: {str(e)}")
        
        # 3. 节点使用模式比较
        try:
            self._plot_node_usage_pattern_comparison(baseline_results)
        except Exception as e:
            logger.warning(f"绘制节点使用模式比较图失败: {str(e)}")
        
        # 4. "不调度"选择比例比较
        try:
            self._plot_skip_ratio_comparison(baseline_results)
        except Exception as e:
            logger.warning(f"绘制'不调度'比例比较图失败: {str(e)}")
    
    def _plot_gpu_evolution_comparison(self, baseline_results: Dict[str, List[Dict[str, Any]]]):
        """绘制GPU分配率演变比较图。"""
        plt.figure(figsize=(12, 6))
        
        for method, results in baseline_results.items():
            if results and 'step_data' in results[0]:
                first_episode = results[0]
                step_data = first_episode['step_data']
                
                # 提取GPU分配率
                steps = [data['step'] for data in step_data]
                gpu_rates = [data.get('gpu_allocation_rate', 0) for data in step_data]
                
                plt.plot(steps, gpu_rates, label=method)
        
        plt.title('GPU Allocation Rate Evolution Comparison (Episode 1)')
        plt.xlabel('Steps')
        plt.ylabel('GPU Allocation Rate')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(self.plots_dir, 'gpu_rate_evolution_comparison.png'))
        plt.close()
    
    def _plot_imbalance_comparison(self, baseline_results: Dict[str, List[Dict[str, Any]]]):
        """绘制资源不平衡度比较图。"""
        imbalance_data = []
        
        for method, results in baseline_results.items():
            for episode in results:
                if 'resource_imbalance' in episode:
                    imbalance_data.append({
                        'Method': method,
                        'Imbalance': episode['resource_imbalance']
                    })
        
        if imbalance_data:
            df = pd.DataFrame(imbalance_data)
            
            plt.figure(figsize=(10, 6))
            sns.boxplot(x='Method', y='Imbalance', data=df)
            plt.title('Imbalance Comparison')
            plt.xlabel('Strategy')
            plt.ylabel('Resource Imbalance')
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(self.plots_dir, 'resource_imbalance_comparison.png'))
            plt.close()
    
    def _plot_node_usage_pattern_comparison(self, baseline_results: Dict[str, List[Dict[str, Any]]]):
        """绘制节点使用模式比较图。"""
        if any('step_data' in results[0] for results in baseline_results.values()):
            plt.figure(figsize=(15, 10))
            plot_idx = 1
            
            for method, results in baseline_results.items():
                if results and 'step_data' in results[0] and results[0]['step_data']:
                    step_data = results[0]['step_data']
                    if 'node_states' in step_data[-1]:
                        # 获取最后一步的节点状态
                        final_node_states = step_data[-1]['node_states']
                        
                        # 提取各资源使用率
                        node_indices = [state['node_idx'] for state in final_node_states]
                        cpu_usage = [state['cpu_usage'] for state in final_node_states]
                        memory_usage = [state['memory_usage'] for state in final_node_states]
                        gpu_usage = [state['gpu_usage'] for state in final_node_states]
                        
                        plt.subplot(len(baseline_results), 1, plot_idx)
                        x = range(len(node_indices))
                        width = 0.25
                        
                        plt.bar([i - width for i in x], cpu_usage, width, label='CPU')
                        plt.bar(x, memory_usage, width, label='Memory')
                        plt.bar([i + width for i in x], gpu_usage, width, label='GPU')
                        
                        plt.title(f'{method} Strategy Node Usage')
                        plt.xlabel('Nodes Index')
                        plt.ylabel('Resource Usage')
                        plt.xticks(x, [f'Node{i}' for i in node_indices])
                        plt.legend()
                        plt.grid(True, alpha=0.3)
                        
                        plot_idx += 1
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_dir, 'node_usage_pattern_comparison.png'))
            plt.close()
    
    def _plot_skip_ratio_comparison(self, baseline_results: Dict[str, List[Dict[str, Any]]]):
        """绘制"不调度"比例比较图。"""
        skip_data = []
        
        for method, results in baseline_results.items():
            for episode in results:
                if 'skip_ratio' in episode:
                    skip_data.append({
                        'Method': method,
                        'Skip Ratio': episode['skip_ratio'] * 100  # 转换为百分比
                    })
        
        if skip_data:
            df = pd.DataFrame(skip_data)
            
            plt.figure(figsize=(10, 6))
            sns.barplot(x='Method', y='Skip Ratio', data=df)
            plt.title('Skip Ratio Comparison')
            plt.xlabel('Strategy')
            plt.ylabel('Skip Ratio (%)')
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(self.plots_dir, 'skip_ratio_comparison.png'))
            plt.close()