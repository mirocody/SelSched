# environment/scheduler_env.py
"""Kubernetes scheduling reinforcement learning environment, compatible with OpenAI Gym interface.

Path: simplified_scheduler/environment/scheduler_env.py
"""

import numpy as np
from typing import Dict, Any, Tuple, List, Optional, Union
import gym
from gym import spaces

from environment.static_cluster import StaticCluster


class K8sSchedulerEnv(gym.Env):
    """Kubernetes scheduling reinforcement learning environment, compatible with OpenAI Gym interface.
    
    This environment implements a K8s-style scheduler simulation supporting round-robin scheduling mechanism.
    The environment uses a static cross-sectional model, generating all Pods and nodes at the start of each episode,
    then sequentially attempting to schedule each Pod. Pods that cannot be immediately scheduled will be retried in the next round.
    
    Attributes:
        cluster: Static cluster instance
        action_space: Action space
        observation_space: Observation space
        reward_weights: Reward weights
    """
    
    metadata = {'render.modes': ['human', 'ansi']}
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize environment.
        
        Args:
            config: Environment configuration
        """
        super(K8sSchedulerEnv, self).__init__()
        
        # Create static cluster
        self.cluster = StaticCluster(config)
        
        # Check if skip action is enabled
        self.enable_skip_action = config.get('enable_skip_action', True)
        
        # Define action space (number of nodes + 1, last one represents "no scheduling")
        if self.enable_skip_action:
            self.action_space = spaces.Discrete(len(self.cluster.nodes) + 1)
        else:
            self.action_space = spaces.Discrete(len(self.cluster.nodes))
        
        # Get node feature dimensions
        env_params = config.get('environment_params', {})
        node_feature_mode = env_params.get('node_feature_mode', 'full')
        node_feature_dim = 3 if node_feature_mode == 'simple' else 9
        
        # Define observation space
        pod_feature_dim = 3
        
        self.observation_space = spaces.Dict({
            'current_pod': spaces.Box(
                low=0, high=1, 
                shape=(pod_feature_dim,),
                dtype=np.float32
            ),
            'nodes': spaces.Box(
                low=-1, high=1, 
                shape=(len(self.cluster.nodes), node_feature_dim),  # Use dynamic dimensions
                dtype=np.float32
            ),
            'action_mask': spaces.Box(
                low=0, high=1,
                shape=(self.action_space.n,),
                dtype=np.float32
            ),
            'round_count': spaces.Discrete(100)
        })
        
        # Reward weights
        self.reward_weights = config.get('reward_weights', {
            'gpu_allocation': 10.0,
            'pod_success': 5.0
        })
    
    def reset(self, seed=None) -> Dict[str, np.ndarray]:
        """Reset environment to initial state.
        
        Args:
            seed: Random seed for shuffling pod order
            
        Returns:
            Dict[str, np.ndarray]: Initial observation state
        """
        # Reset cluster, passing seed
        state = self.cluster.reset(seed=seed)
        
        # Convert to numpy arrays
        return self._process_state(state)
    
    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        """Execute one step of environment interaction.
        
        Args:
            action: Action, representing selected node index (0~n-1) or no scheduling (n)
            
        Returns:
            Tuple: (observation, reward, done, info)
                - observation: New observation state
                - reward: Reward value
                - done: Whether episode is finished
                - info: Additional information
        """
        # Execute action
        state, reward, done, info = self.cluster.step(action)
        
        # Convert to numpy arrays
        observation = self._process_state(state)
        
        return observation, reward, done, info
    
    def _process_state(self, state: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Process state, converting lists to numpy arrays.
        
        Args:
            state: Raw state dictionary
            
        Returns:
            Dict[str, np.ndarray]: Processed state dictionary
        """
        processed = {}
        
        if state['current_pod'] is not None:
            processed['current_pod'] = np.array(state['current_pod'], dtype=np.float32)
        else:
            # If no current Pod (all Pods scheduled), provide a zero vector
            processed['current_pod'] = np.zeros(3, dtype=np.float32)
            
        processed['nodes'] = np.array(state['nodes'], dtype=np.float32)
        processed['action_mask'] = np.array(state['action_mask'], dtype=np.float32)
        processed['round_count'] = np.array(state.get('round_count', 0), dtype=np.int32)
        
        return processed
    
    def render(self, mode: str = 'human') -> Optional[str]:
        """Render current environment state.
        
        Args:
            mode: Render mode, default is 'human'
            
        Returns:
            Optional[str]: If mode is 'human', return None; if mode is 'ansi', return state string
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
        
        # Print current Pod information
        if self.cluster.current_pod_idx < len(self.cluster.current_round_queue):
            current_pod = self.cluster.current_round_queue[self.cluster.current_pod_idx]
            output_str += f"\nCurrent Pod: {current_pod}\n"
        else:
            output_str += "\nAll pods scheduled or skipped.\n"
        
        # Print node status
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
        """Get action mask for current state.
        
        Returns:
            np.ndarray: Action mask with dimensions (num_nodes+1), values are 0 or 1
        """
        state = self.cluster.get_state()
        return np.array(state['action_mask'], dtype=np.float32)
    
    def close(self):
        """Clean up environment resources."""
        pass