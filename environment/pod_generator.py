"""Pod generator for generating random diversified Pod configurations.

Path: simplified_scheduler/environment/pod_generator.py
"""

import random
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Union


class PodGenerator:
    """Pod generator that generates random Pods based on configuration.
    
    This generator supports multiple Pod types, each with baseline configuration.
    Can set quantity or proportion for each type, add random perturbations to baseline configuration,
    and can randomly sort generated Pods or sort by class clustering.
    
    Attributes:
        config: Generator configuration
        pod_types: Pod type configurations
        generated_pods: Generated Pod list
        pod_class_map: Pod to class mapping
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize Pod generator.
        
        Args:
            config: Generator configuration
        """
        self.config = config
        self.pod_types = self.config.get('pod_generation', {}).get('pod_types', {})
        self.generated_pods = []
        self.pod_class_map = {}  # Record which class each Pod belongs to
    
    def generate_pods(self) -> List[Dict[str, Any]]:
        """Generate Pod list.
        
        Generate a set of random Pods based on configuration.
        
        Returns:
            List[Dict[str, Any]]: Pod configuration list
        """
        # Clear previous generation results
        self.generated_pods = []
        self.pod_class_map = {}
        
        total_count = self.config.get('pod_generation', {}).get('total_count', 100)
        
        # 1. Calculate Pod count for each type
        pod_counts = self._calculate_pod_counts(total_count)
        
        # 2. Generate Pods for each type
        class_pods = {}  # Pods grouped by class
        
        for pod_type, count in pod_counts.items():
            # Get baseline configuration
            base_config = self.pod_types.get(pod_type, {})
            
            # Generate specified number of Pods
            pods_of_type = self._generate_pods_of_type(pod_type, base_config, count)
            class_pods[pod_type] = pods_of_type
            
            # Record Pod class
            for pod in pods_of_type:
                self.pod_class_map[pod['name']] = pod_type
        
        # 3. Sort Pods according to sorting strategy
        sorting_strategy = self.config.get('pod_generation', {}).get('sorting_strategy', 'random')
        
        if sorting_strategy == 'random':
            # Complete random sorting
            all_pods = []
            for pods in class_pods.values():
                all_pods.extend(pods)
            random.shuffle(all_pods)
            self.generated_pods = all_pods
        
        elif sorting_strategy == 'class_grouped':
            # Class clustering sorting
            type_order = list(pod_counts.keys())
            random.shuffle(type_order)  # Randomize class order
            
            all_pods = []
            for pod_type in type_order:
                all_pods.extend(class_pods[pod_type])
            
            self.generated_pods = all_pods
        
        else:
            # Default by class order
            all_pods = []
            for pod_type in self.pod_types.keys():
                if pod_type in class_pods:
                    all_pods.extend(class_pods[pod_type])
            
            self.generated_pods = all_pods
        
        return self.generated_pods
    
    def _calculate_pod_counts(self, total_count: int) -> Dict[str, int]:
        """Calculate Pod count for each type.
        
        Args:
            total_count: Total Pod count
            
        Returns:
            Dict[str, int]: Pod count for each type
        """
        # Get ratio configuration for each type
        type_ratios = {}
        total_ratio = 0.0
        
        for pod_type, config in self.pod_types.items():
            ratio = config.get('ratio', 1.0)
            type_ratios[pod_type] = ratio
            total_ratio += ratio
        
        # Calculate counts based on ratios
        pod_counts = {}
        remaining = total_count
        
        for pod_type, ratio in type_ratios.items():
            if pod_type == list(type_ratios.keys())[-1]:
                # Last type gets all remaining count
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
        """Generate Pods of specified type.
        
        Args:
            pod_type: Pod type
            base_config: Baseline configuration
            count: Number to generate
            
        Returns:
            List[Dict[str, Any]]: Pod configuration list
        """
        pods = []
        
        # Get baseline resource configuration
        base_cpu = base_config.get('cpu_request', 1.0)
        base_memory = base_config.get('memory_request', 1024)
        base_gpu = base_config.get('gpu_request', 0)
        
        # Get perturbation configuration
        variation = base_config.get('variation', 0.2)  # Default 20% perturbation
        
        # Get perturbation distribution
        distribution = base_config.get('distribution', 'uniform')
        
        # Generate specified number of Pods
        for i in range(count):
            # Generate random perturbation resource requirements
            if distribution == 'uniform':
                # Uniform distribution perturbation
                cpu_variation = random.uniform(-variation, variation)
                memory_variation = random.uniform(-variation, variation)
                gpu_variation = random.uniform(-variation, variation) if base_gpu > 0 else 0
            
            elif distribution == 'normal':
                # Normal distribution perturbation
                cpu_variation = np.random.normal(0, variation/2)
                memory_variation = np.random.normal(0, variation/2)
                gpu_variation = np.random.normal(0, variation/2) if base_gpu > 0 else 0
                
                # Limit to reasonable range
                cpu_variation = max(min(cpu_variation, variation), -variation)
                memory_variation = max(min(memory_variation, variation), -variation)
                gpu_variation = max(min(gpu_variation, variation), -variation)
            
            else:
                # Default no perturbation
                cpu_variation = 0
                memory_variation = 0
                gpu_variation = 0
            
            # Calculate final resource requirements
            cpu_request = max(0.1, base_cpu * (1 + cpu_variation))
            memory_request = max(128, int(base_memory * (1 + memory_variation)))
            
            # GPU needs special handling to ensure it's an integer
            if base_gpu > 0:
                # For GPU, we usually want its change to be discrete
                # For example, baseline is 2, max change ±1, so possible values are 1, 2, 3
                max_gpu_change = max(1, int(base_gpu * variation))
                gpu_change = random.randint(-max_gpu_change, max_gpu_change)
                gpu_request = max(1, base_gpu + gpu_change)
            else:
                gpu_request = 0
            
            # Create Pod configuration
            pod = {
                'name': f"{pod_type}-{i}",
                'cpu_request': cpu_request,
                'memory_request': memory_request,
                'gpu_request': gpu_request
            }
            
            pods.append(pod)
        
        return pods
    
    def get_pod_class(self, pod_name: str) -> Optional[str]:
        """Get Pod class.
        
        Args:
            pod_name: Pod name
            
        Returns:
            Optional[str]: Pod class, returns None if not exists
        """
        return self.pod_class_map.get(pod_name)