# Demo Configuration Template for SelSched
# This file demonstrates how to configure the scheduling environment
# Users should customize these parameters based on their specific requirements

CONFIG = {
    # Cluster Configuration
    # Define your cluster nodes with their resource capacities
    'nodes': [
        # Example node structure:
        # {'name': 'node-name', 'cpu': <cpu_cores>, 'memory': <memory_in_MB>, 'gpu': <gpu_count>,
        #  'cpu_used': 0, 'memory_used': 0, 'gpu_used': 0}
        
        # Add your nodes here, e.g.:
        # {'name': 'node-0', 'cpu': 64, 'memory': 256000, 'gpu': 8, 
        #  'cpu_used': 0, 'memory_used': 0, 'gpu_used': 0},
        # {'name': 'node-1', 'cpu': 32, 'memory': 128000, 'gpu': 4,
        #  'cpu_used': 0, 'memory_used': 0, 'gpu_used': 0},
    ],
    
    # Pod/Workload Configuration
    # Define the pods (tasks) to be scheduled with their resource requirements
    'pods': [
        # Example pod structure:
        # {'name': 'pod-name', 'cpu_request': <cpu_cores>, 'memory_request': <memory_in_MB>, 'gpu_request': <gpu_count>}
        
        # Add your workload here based on your use case, e.g.:
        # Memory-intensive tasks
        # {'name': 'memory-task-0', 'cpu_request': 8, 'memory_request': 64000, 'gpu_request': 0},
        
        # GPU tasks
        # {'name': 'gpu-task-0', 'cpu_request': 16, 'memory_request': 32000, 'gpu_request': 2},
        
        # Mixed workloads
        # {'name': 'mixed-task-0', 'cpu_request': 4, 'memory_request': 16000, 'gpu_request': 1},
    ],
    
    # Pod Generation Settings (optional)
    # Control how pods are generated or shuffled during training
    'pod_generation': {
        'enabled': False,               # Enable dynamic pod generation
        'regenerate_each_episode': False,  # Generate new pods each episode
        'shuffle_pods': True,           # Shuffle pod order each episode for training diversity
    },
    
    # Reward Function Weights
    # Adjust these weights to prioritize different optimization objectives
    'reward_weights': {
        'gpu_allocation': 10.0,         # Weight for GPU allocation rate
        'pod_success': 5.0,             # Weight for successful pod placements
        # Add custom reward components as needed:
        # 'cpu_utilization': 1.0,      # Weight for CPU utilization
        # 'memory_utilization': 1.0,   # Weight for memory utilization
    },
    
    # Environment Parameters
    'environment_params': {
        'max_rounds': 1,                # Maximum scheduling rounds per episode
        'round_penalty': 0,             # Penalty for using multiple rounds
        'max_ineffective_rounds': 1,   # Maximum rounds without successful placement
        # Add more environment settings as needed
    },
    
    # PPO Training Parameters (optional)
    'ppo_params': {
        'use_attention': True,          # Enable attention mechanism for better scalability
        'learning_rate': 3e-4,          # Learning rate for PPO
        'batch_size': 64,               # Batch size for training
        'epochs': 10,                   # PPO update epochs
        'clip_param': 0.2,              # PPO clipping parameter
        'value_loss_coef': 0.5,         # Value loss coefficient
        'entropy_coef': 0.01,           # Entropy bonus coefficient
        # Add more PPO parameters as needed
    },
    
    # Network Architecture (optional)
    'network_params': {
        'hidden_dim': 256,              # Hidden layer dimension
        'num_layers': 3,                # Number of hidden layers
        'dropout': 0.1,                 # Dropout rate
        # Add more network parameters as needed
    }
}

# Example: Creating configurations programmatically
# You can also generate configurations dynamically:

def create_config(num_nodes=10, num_pods=50, node_specs=None, pod_distribution=None):
    """
    Helper function to create configurations programmatically
    
    Args:
        num_nodes: Number of nodes in the cluster
        num_pods: Total number of pods to schedule
        node_specs: Dictionary specifying node resource specifications
        pod_distribution: Dictionary specifying pod type distribution
    
    Returns:
        CONFIG dictionary
    """
    # Default node specifications
    if node_specs is None:
        node_specs = {'cpu': 64, 'memory': 256000, 'gpu': 8}
    
    # Create nodes
    nodes = [
        {'name': f'node-{i}', 
         'cpu': node_specs['cpu'], 
         'memory': node_specs['memory'], 
         'gpu': node_specs['gpu'],
         'cpu_used': 0, 'memory_used': 0, 'gpu_used': 0}
        for i in range(num_nodes)
    ]
    
    # Default pod distribution
    if pod_distribution is None:
        pod_distribution = {
            'small': 0.3,   # 30% small pods
            'medium': 0.5,  # 50% medium pods
            'large': 0.2    # 20% large pods
        }
    
    # Create pods based on distribution
    pods = []
    pod_specs = {
        'small': {'cpu_request': 4, 'memory_request': 16000, 'gpu_request': 0},
        'medium': {'cpu_request': 8, 'memory_request': 32000, 'gpu_request': 1},
        'large': {'cpu_request': 16, 'memory_request': 64000, 'gpu_request': 2}
    }
    
    for pod_type, ratio in pod_distribution.items():
        count = int(num_pods * ratio)
        for i in range(count):
            pod = {'name': f'{pod_type}-pod-{i}', **pod_specs[pod_type]}
            pods.append(pod)
    
    return {
        'nodes': nodes,
        'pods': pods,
        'pod_generation': {
            'shuffle_pods': True,
        },
        'reward_weights': {
            'gpu_allocation': 10.0,
            'pod_success': 5.0
        },
        'environment_params': {
            'max_rounds': 1,
            'round_penalty': 0,
            'max_ineffective_rounds': 1
        }
    }

# Example usage:
# CONFIG = create_config(num_nodes=30, num_pods=100)

# Export a default empty configuration that users should fill in
# This ensures the code can import CONFIG from this module
CONFIG = {
    'nodes': [],  # Users should add their nodes here
    'pods': [],   # Users should add their pods here
    'pod_generation': {
        'shuffle_pods': True,
    },
    'reward_weights': {
        'gpu_allocation': 10.0,
        'pod_success': 5.0
    },
    'environment_params': {
        'max_rounds': 1,
        'round_penalty': 0,
        'max_ineffective_rounds': 1
    },
    'seed': 42  # Default random seed
}