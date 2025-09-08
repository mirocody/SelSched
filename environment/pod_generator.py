"""Pod生成器，用于生成随机多样化的Pod配置。

Path: simplified_scheduler/environment/pod_generator.py
"""

import random
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Union


class PodGenerator:
    """Pod生成器，根据配置生成随机的Pod。
    
    这个生成器支持多种Pod类型，每种类型有基准配置。
    可以设置每种类型的数量或比例，在基准配置上添加随机扰动，
    并可以随机排序生成的Pod或按类别聚集排序。
    
    属性:
        config: 生成器配置
        pod_types: Pod类型配置
        generated_pods: 生成的Pod列表
        pod_class_map: Pod到类别的映射
    """
    
    def __init__(self, config: Dict[str, Any]):
        """初始化Pod生成器。
        
        参数:
            config: 生成器配置
        """
        self.config = config
        self.pod_types = self.config.get('pod_generation', {}).get('pod_types', {})
        self.generated_pods = []
        self.pod_class_map = {}  # 记录每个Pod属于哪个类别
    
    def generate_pods(self) -> List[Dict[str, Any]]:
        """生成Pod列表。
        
        根据配置生成一组随机的Pod。
        
        返回:
            List[Dict[str, Any]]: Pod配置列表
        """
        # 清空之前的生成结果
        self.generated_pods = []
        self.pod_class_map = {}
        
        total_count = self.config.get('pod_generation', {}).get('total_count', 100)
        
        # 1. 计算每种类型的Pod数量
        pod_counts = self._calculate_pod_counts(total_count)
        
        # 2. 为每种类型生成Pod
        class_pods = {}  # 按类别分组的Pod
        
        for pod_type, count in pod_counts.items():
            # 获取基准配置
            base_config = self.pod_types.get(pod_type, {})
            
            # 生成指定数量的Pod
            pods_of_type = self._generate_pods_of_type(pod_type, base_config, count)
            class_pods[pod_type] = pods_of_type
            
            # 记录Pod类别
            for pod in pods_of_type:
                self.pod_class_map[pod['name']] = pod_type
        
        # 3. 根据排序策略对Pod进行排序
        sorting_strategy = self.config.get('pod_generation', {}).get('sorting_strategy', 'random')
        
        if sorting_strategy == 'random':
            # 完全随机排序
            all_pods = []
            for pods in class_pods.values():
                all_pods.extend(pods)
            random.shuffle(all_pods)
            self.generated_pods = all_pods
        
        elif sorting_strategy == 'class_grouped':
            # 类别聚集排序
            type_order = list(pod_counts.keys())
            random.shuffle(type_order)  # 随机化类别顺序
            
            all_pods = []
            for pod_type in type_order:
                all_pods.extend(class_pods[pod_type])
            
            self.generated_pods = all_pods
        
        else:
            # 默认按照类别顺序
            all_pods = []
            for pod_type in self.pod_types.keys():
                if pod_type in class_pods:
                    all_pods.extend(class_pods[pod_type])
            
            self.generated_pods = all_pods
        
        return self.generated_pods
    
    def _calculate_pod_counts(self, total_count: int) -> Dict[str, int]:
        """计算每种类型的Pod数量。
        
        参数:
            total_count: Pod总数
            
        返回:
            Dict[str, int]: 每种类型的Pod数量
        """
        # 获取每种类型的比例配置
        type_ratios = {}
        total_ratio = 0.0
        
        for pod_type, config in self.pod_types.items():
            ratio = config.get('ratio', 1.0)
            type_ratios[pod_type] = ratio
            total_ratio += ratio
        
        # 根据比例计算数量
        pod_counts = {}
        remaining = total_count
        
        for pod_type, ratio in type_ratios.items():
            if pod_type == list(type_ratios.keys())[-1]:
                # 最后一种类型分配剩余的所有数量
                pod_counts[pod_type] = remaining
            else:
                count = int(total_count * ratio / total_ratio)
                pod_counts[pod_type] = count
                remaining -= count
        
        return pod_counts
    
    def _generate_pods_of_type(self, 
                              pod_type: str, 
                              base_config: Dict[str, Any], 
                              count: int) -> List[Dict[str, Any]]:
        """生成指定类型的Pod。
        
        参数:
            pod_type: Pod类型
            base_config: 基准配置
            count: 生成数量
            
        返回:
            List[Dict[str, Any]]: Pod配置列表
        """
        pods = []
        
        # 获取基准资源配置
        base_cpu = base_config.get('cpu_request', 1.0)
        base_memory = base_config.get('memory_request', 1024)
        base_gpu = base_config.get('gpu_request', 0)
        
        # 获取扰动配置
        variation = base_config.get('variation', 0.2)  # 默认20%的扰动
        
        # 获取扰动分布
        distribution = base_config.get('distribution', 'uniform')
        
        # 生成指定数量的Pod
        for i in range(count):
            # 生成随机扰动的资源需求
            if distribution == 'uniform':
                # 均匀分布扰动
                cpu_variation = random.uniform(-variation, variation)
                memory_variation = random.uniform(-variation, variation)
                gpu_variation = random.uniform(-variation, variation) if base_gpu > 0 else 0
            
            elif distribution == 'normal':
                # 正态分布扰动
                cpu_variation = np.random.normal(0, variation/2)
                memory_variation = np.random.normal(0, variation/2)
                gpu_variation = np.random.normal(0, variation/2) if base_gpu > 0 else 0
                
                # 限制在合理范围内
                cpu_variation = max(min(cpu_variation, variation), -variation)
                memory_variation = max(min(memory_variation, variation), -variation)
                gpu_variation = max(min(gpu_variation, variation), -variation)
            
            else:
                # 默认无扰动
                cpu_variation = 0
                memory_variation = 0
                gpu_variation = 0
            
            # 计算最终资源需求
            cpu_request = max(0.1, base_cpu * (1 + cpu_variation))
            memory_request = max(128, int(base_memory * (1 + memory_variation)))
            
            # GPU需要特殊处理，确保它是整数
            if base_gpu > 0:
                # 对于GPU，我们通常希望它的变化是离散的
                # 例如，基准是2，最多变化±1，所以可能是1, 2, 3
                max_gpu_change = max(1, int(base_gpu * variation))
                gpu_change = random.randint(-max_gpu_change, max_gpu_change)
                gpu_request = max(1, base_gpu + gpu_change)
            else:
                gpu_request = 0
            
            # 创建Pod配置
            pod = {
                'name': f"{pod_type}-{i}",
                'cpu_request': cpu_request,
                'memory_request': memory_request,
                'gpu_request': gpu_request
            }
            
            pods.append(pod)
        
        return pods
    
    def get_pod_class(self, pod_name: str) -> Optional[str]:
        """获取Pod的类别。
        
        参数:
            pod_name: Pod名称
            
        返回:
            Optional[str]: Pod类别，如果不存在则返回None
        """
        return self.pod_class_map.get(pod_name)