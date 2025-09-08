# environment/static_cluster.py
"""Static cluster simulator, manages node and Pod resource allocation, supports round-robin scheduling.
Added maximum round limit to support ablation experiments.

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

# Add logger
logger = logging.getLogger("StaticCluster")

class StaticCluster:
    """Static cluster simulator, manages node and Pod resource allocation.
    
    This class implements a K8s-style scheduler simulator that supports round-robin scheduling mechanism.
    At the start of each episode, all Pods and nodes are generated, then static scheduling decisions are made.
    For unscheduled Pods, they will be retried in the next round until all Pods cannot be scheduled.
    
    Attributes:
        nodes: List of cluster nodes
        pods: List of Pods to be scheduled
        scheduled_pods: List of scheduled Pods
        current_round_queue: Pod queue for current round to be scheduled
        next_round_queue: Pod queue for next round to be scheduled
        current_pod_idx: Index in current round queue
        max_capacities: Maximum resource capacity of cluster
        round_count: Current scheduling round
        max_rounds: Maximum allowed scheduling rounds (newly added)
        max_ineffective_rounds: Maximum consecutive ineffective rounds
        round_penalty: Round penalty coefficient for penalizing too many rounds
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize static cluster."""
        self.config = config  # Save configuration for use in reset
        self.nodes = []
        self.pods = []
        self.scheduled_pods = []
        self.current_round_queue = [] # Current round queue
        self.next_round_queue = []    # Next round queue
        self.current_pod_idx = 0
        self.max_capacities = {}
        self.round_count = 0  # Scheduling round count
        
        # Added: Maximum round limit (for ablation experiments)
        env_params = config.get('environment_params', {})
        self.max_rounds = env_params.get('max_rounds', float('inf'))  # Default unlimited
        self.node_feature_mode = env_params.get('node_feature_mode', 'full')
        
        # Check if skip action is enabled
        self.enable_skip_action = config.get('enable_skip_action', True)

        # Consecutive ineffective round limit and penalty coefficient
        self.max_ineffective_rounds = env_params.get('max_ineffective_rounds', 3)
        self.round_penalty = env_params.get('round_penalty', 100.0)
        self.consecutive_ineffective_rounds = 0  # Consecutive ineffective round count
        self.round_scheduled_count = 0  # Number of Pods scheduled in current round
        
        # Record scheduling round information
        logger.info(f"Initialize cluster, set max rounds: {self.max_rounds}, max consecutive ineffective rounds: {self.max_ineffective_rounds}, round penalty: {self.round_penalty}")
        
        # Create nodes
        self._create_nodes(config)
        
        # Create Pods
        if config.get('pod_generation', {}).get('enabled', False):
            # Use Pod generator
            pod_generator = PodGenerator(config)
            pod_configs = pod_generator.generate_pods()
            self._create_pods_from_configs(pod_configs)
        else:
            # Use predefined Pod configuration
            self._create_pods(config)

        # Save initial pod configuration for rebuilding pods during each reset
        self.initial_pod_configs = []
        for pod in self.pods:
            self.initial_pod_configs.append({
                'name': pod.name,
                'cpu_request': pod.cpu_request,
                'memory_request': pod.memory_request,
                'gpu_request': pod.gpu_request
            })     

        # Update maximum capacities
        self.max_capacities = get_cluster_capacities(self.nodes)
    
    def _create_nodes(self, config: Dict[str, Any]):
        """Create nodes based on configuration.
        
        Args:
            config: Cluster configuration
        """
        node_configs = config.get('nodes', [])
        for i, node_config in enumerate(node_configs):
            node_name = node_config.get('name', f"node-{i}")
            cpu = node_config.get('cpu', 1)
            memory = node_config.get('memory', 1024)
            gpu = node_config.get('gpu', 0)
            
            # Get initial resource usage of node (if any)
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
        """Create Pods to be scheduled based on configuration.
        
        Args:
            config: Cluster configuration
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
        """Create Pods based on Pod configuration list.
        
        Args:
            pod_configs: Pod configuration list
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
        """Reset cluster state.
        
        Args:
            seed: Random seed, if provided, used to shuffle pod order
        """
        # Reset scheduling round and consecutive ineffective round count
        self.round_count = 0
        self.consecutive_ineffective_rounds = 0
        self.round_scheduled_count = 0
        
        # Reset Skip action statistics
        self.strategic_skip_count = 0  # Strategic skip count (nodes available but chose to skip)
        self.forced_skip_count = 0  # Forced skip count (no nodes available)
        self.total_skip_count = 0  # Total skip count
        
        # Handle node reset
        node_configs = self.config.get('nodes', [])
        for i, node in enumerate(self.nodes):
            # If configuration has initial resource usage, use configuration values
            if i < len(node_configs):
                node_config = node_configs[i]
                cpu_used = node_config.get('cpu_used', 0)
                memory_used = node_config.get('memory_used', 0)
                gpu_used = node_config.get('gpu_used', 0)
                node.reset(cpu_used, memory_used, gpu_used)
            else:
                # Otherwise completely reset
                node.reset()
        
        # Check if Pod regeneration is needed
        regenerate_pods = self.config.get('pod_generation', {}).get('regenerate_each_episode', False)
        
        if self.config.get('pod_generation', {}).get('enabled', False) and regenerate_pods:
            # Clear existing Pods
            self.pods = []
            self.scheduled_pods = []
            
            # Regenerate Pods
            pod_generator = PodGenerator(self.config)
            pod_configs = pod_generator.generate_pods()
            self._create_pods_from_configs(pod_configs)
            
            # Update maximum capacities (if Pod resources change significantly)
            self.max_capacities = get_cluster_capacities(self.nodes)
        else:
            # Recreate pods, ensuring starting from same initial state each time
            self.pods = []
            self.scheduled_pods = []
            
            # Recreate pods from saved initial configuration
            for pod_config in self.initial_pod_configs:
                pod = Pod(
                    name=pod_config['name'],
                    cpu_request=pod_config['cpu_request'],
                    memory_request=pod_config['memory_request'],
                    gpu_request=pod_config['gpu_request']
                )
                self.pods.append(pod)
            
            # Check if pod order shuffling is needed
            shuffle_pods = self.config.get('pod_generation', {}).get('shuffle_pods', False)
            if shuffle_pods:
                if seed is not None:
                    # Use provided seed to create a new Random instance, ensuring consistency
                    rng = random.Random(seed)
                    rng.shuffle(self.pods)
                else:
                    # When no seed provided, use default random module to shuffle
                    random.shuffle(self.pods)
        
        # Initialize queues
        self.current_round_queue = self.pods.copy()
        self.next_round_queue = []
        self.current_pod_idx = 0
        
        # Return initial state
        return self.get_state()
    
    def get_state(self) -> Dict[str, Any]:
        """Get current cluster state.
        
        Returns:
            Dict: Dictionary containing current Pod and all node states
        """
        # If current round queue is empty, try to start a new round
        if not self.current_round_queue or self.current_pod_idx >= len(self.current_round_queue):
            # Check if there are Pods for the next round
            if self.next_round_queue:
                # Check if maximum round limit is reached (newly added)
                if self.round_count + 1 >= self.max_rounds:
                    logger.info(f"Reached maximum round limit ({self.max_rounds}), terminating episode")
                    return self._get_terminal_state()
                
                # Check if any Pod can be scheduled
                if self._check_any_pod_schedulable(self.next_round_queue):
                    # Check if current round has scheduled Pods
                    if self.round_scheduled_count == 0:
                        # This round scheduled no Pods, increase consecutive ineffective round count
                        self.consecutive_ineffective_rounds += 1
                        logger.warning(f"Round {self.round_count} scheduled no Pods, consecutive ineffective rounds: {self.consecutive_ineffective_rounds}")
                    else:
                        # This round scheduled Pods, reset consecutive ineffective round count
                        self.consecutive_ineffective_rounds = 0
                        logger.info(f"Round {self.round_count} successfully scheduled {self.round_scheduled_count} Pods")
                    
                    # Start a new round
                    self.current_round_queue = self.next_round_queue
                    self.next_round_queue = []
                    self.current_pod_idx = 0
                    self.round_count += 1
                    self.round_scheduled_count = 0  # Reset current round scheduling count
                    
                    # Record round information
                    logger.info(f"Starting round {self.round_count} scheduling, queue length: {len(self.current_round_queue)}")
                    
                    # Check if maximum consecutive ineffective rounds exceeded
                    if self.consecutive_ineffective_rounds >= self.max_ineffective_rounds:
                        logger.warning(f"Reached maximum consecutive ineffective round limit ({self.max_ineffective_rounds}), terminating episode")
                        return self._get_terminal_state()
                else:
                    # No Pod can be scheduled, return terminal state
                    return self._get_terminal_state()
            else:
                # No more Pods need scheduling
                return self._get_terminal_state()
        
        # Get current Pod
        current_pod = self.current_round_queue[self.current_pod_idx]
        
        # Generate action mask
        if self.enable_skip_action:
            action_mask = np.zeros(len(self.nodes) + 1)  # Last bit represents "no scheduling" option
            action_mask[-1] = 1  # "No scheduling" option is always feasible
        else:
            action_mask = np.zeros(len(self.nodes))
        
        # Check which nodes can accommodate current Pod
        has_valid_node = False
        for i, node in enumerate(self.nodes):
            if node.can_fit(current_pod):
                action_mask[i] = 1
                has_valid_node = True
        
        # If skip action is disabled and no available nodes, special handling needed
        if not self.enable_skip_action and not has_valid_node:
            # Allow selecting first node (will be handled as skip in step)
            action_mask[0] = 1
        
        return {
            'current_pod': get_pod_state(current_pod, self.nodes),
            'nodes': get_node_states(self.nodes, current_pod, self.node_feature_mode),  # Pass feature_mode
            'action_mask': action_mask,
            'done': False,
            'round_count': self.round_count
        }
    
    def _get_terminal_state(self) -> Dict[str, Any]:
        """Get terminal state."""
        return {
            'current_pod': None,
            'nodes': get_node_states(self.nodes, feature_mode=self.node_feature_mode),  # Pass feature_mode
            'action_mask': np.zeros(len(self.nodes) + 1),
            'done': True,
            'round_count': self.round_count
        }
    
    def _check_any_pod_schedulable(self, pod_list: List[Pod]) -> bool:
        """Check if any Pod in the list can be scheduled to any node.
        
        Args:
            pod_list: Pod list
            
        Returns:
            bool: Returns True if any Pod can be scheduled
        """
        for pod in pod_list:
            for node in self.nodes:
                if node.can_fit(pod):
                    return True
        return False
    
    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Execute one step of scheduling decision.
        
        Args:
            action: Scheduling decision, value range [0, num_nodes],
                   where [0, num_nodes-1] represents node index, num_nodes represents no scheduling
                   
        Returns:
            Tuple: (next_state, reward, done, info)
        """
        # Check if maximum round limit has been reached (newly added)
        if self.round_count >= self.max_rounds:
            logger.warning(f"Maximum round limit reached ({self.max_rounds}), forcing termination")
            state = self._get_terminal_state()
            # Calculate terminal reward
            reward = self._calculate_terminal_reward()
            return state, reward, True, self._get_info(max_rounds_reached=True)
        
        # Check if maximum consecutive ineffective rounds reached
        if self.consecutive_ineffective_rounds >= self.max_ineffective_rounds:
            logger.warning(f"Maximum consecutive ineffective round limit reached ({self.max_ineffective_rounds}), forcing termination")
            state = self._get_terminal_state()
            # Calculate penalty reward
            reward = -self.round_penalty  # Give severe penalty
            return state, reward, True, self._get_info(force_termination=True)
            
        # If no Pod currently awaiting scheduling, return terminal state
        if not self.current_round_queue or self.current_pod_idx >= len(self.current_round_queue):
            state = self.get_state()
            return state, 0.0, True, self._get_info()
        
        # Get current Pod
        current_pod = self.current_round_queue[self.current_pod_idx]
        scheduled = False
        
        # Execute scheduling decision
        is_skip_action = (self.enable_skip_action and action == len(self.nodes))
        
        if not is_skip_action and action < len(self.nodes):  # Select node
            node = self.nodes[action]
            if node.can_fit(current_pod):
                # Schedule Pod to node
                node.allocate(current_pod)
                self.scheduled_pods.append(current_pod)
                scheduled = True
                # Increase current round successful scheduling count
                self.round_scheduled_count += 1
        elif is_skip_action:  # Choose not to schedule (only when skip action is enabled)
            # Check if any node can accommodate current Pod
            has_feasible_node = any(node.can_fit(current_pod) for node in self.nodes)
            
            if has_feasible_node:
                # Nodes available but chose to skip - strategic skip
                self.strategic_skip_count += 1
            else:
                # No nodes available - forced skip
                self.forced_skip_count += 1
            
            self.total_skip_count += 1
            
            # Add Pod to next round queue
            self.next_round_queue.append(current_pod)
        elif not self.enable_skip_action and not scheduled:
            # If skip action disabled and cannot schedule, directly skip this Pod
            # Do not add it to next round queue
            pass
        
        # Move to next Pod
        self.current_pod_idx += 1
        
        # Calculate immediate reward
        reward = self._calculate_step_reward(scheduled, action)
        
        # Check if current round is complete
        if self.current_pod_idx >= len(self.current_round_queue):
            # Current round ended, check if need to start new round
            # Only have next round when skip action is enabled
            if self.enable_skip_action and self.next_round_queue and self._check_any_pod_schedulable(self.next_round_queue):
                # Check if maximum round limit will be reached (newly added)
                if self.round_count + 1 >= self.max_rounds:
                    logger.info(f"About to reach maximum round limit ({self.max_rounds}), ending episode")
                    done = True
                    # Add terminal reward
                    reward += self._calculate_terminal_reward()
                else:
                    # Check if current round has scheduled Pods
                    if self.round_scheduled_count == 0:
                        # This round scheduled no Pods, increase consecutive ineffective round count
                        self.consecutive_ineffective_rounds += 1
                        logger.warning(f"Round {self.round_count} scheduled no Pods, consecutive ineffective rounds: {self.consecutive_ineffective_rounds}")
                    else:
                        # This round scheduled Pods, reset consecutive ineffective round count
                        self.consecutive_ineffective_rounds = 0
                        logger.info(f"Round {self.round_count} successfully scheduled {self.round_scheduled_count} Pods")
                    
                    # Start new round
                    self.current_round_queue = self.next_round_queue
                    self.next_round_queue = []
                    self.current_pod_idx = 0
                    self.round_count += 1
                    self.round_scheduled_count = 0  # Reset current round scheduling count
                    
                    # Record round transition
                    logger.info(f"Completed round {self.round_count-1}, starting round {self.round_count}, queue length: {len(self.current_round_queue)}")
                    
                    # Check if maximum consecutive ineffective rounds exceeded
                    if self.consecutive_ineffective_rounds >= self.max_ineffective_rounds:
                        logger.warning(f"Reached maximum consecutive ineffective round limit ({self.max_ineffective_rounds}), terminating episode")
                        done = True
                        # Add round penalty
                        reward -= self.round_penalty
                    else:
                        done = False
            else:
                # All Pods completed scheduling or cannot be scheduled
                done = True
                # Add terminal reward
                reward += self._calculate_terminal_reward()
        else:
            done = False
        
        # If all Pods have been scheduled, should also end
        if len(self.scheduled_pods) == len(self.pods):
            done = True
            if reward == self._calculate_step_reward(scheduled, action):
                # If terminal reward hasn't been added yet, add it now
                reward += self._calculate_terminal_reward()
        
        # Get next state
        next_state = self.get_state()
        
        # Prepare info dictionary
        info = self._get_info()
        info['scheduled'] = scheduled
        info['round_count'] = self.round_count
        info['unschedulable_pods'] = len(self.next_round_queue)
        info['consecutive_ineffective_rounds'] = self.consecutive_ineffective_rounds
        
        return next_state, reward, done, info
    
    def _calculate_step_reward(self, scheduled: bool, action: int) -> float:
        """Calculate single-step reward.
        
        Args:
            scheduled: Whether scheduling was successful
            action: Action executed
            
        Returns:
            float: Reward value
        """
        if self.enable_skip_action and action == len(self.nodes):  # Choose not to schedule
            # Smaller penalty, as sometimes not scheduling may be the right choice
            return -0.1
        elif scheduled:  # Successfully scheduled to node
            # Give different rewards based on whether scheduled Pod needs GPU
            current_pod_idx = self.current_pod_idx - 1  # Already moved to next
            if 0 <= current_pod_idx < len(self.current_round_queue):
                pod = self.current_round_queue[current_pod_idx]
                if pod.gpu_request > 0:
                    # GPU Pod successfully scheduled, give higher reward
                    return 5.0
                else:
                    # Non-GPU Pod successfully scheduled
                    return 0.5
            return 1.0  # Default reward
        else:  # Scheduling failed (should be avoided through action mask mechanism)
            return -1.0
    
    def _calculate_terminal_reward(self) -> float:
        """Calculate terminal reward (based on GPU allocation rate and Pod success rate).
        
        Returns:
            float: Terminal reward value
        """
        # Calculate GPU allocation rate (main metric)
        gpu_allocation_rate = calculate_gpu_allocation_rate(self.nodes)
        
        # Calculate Pod scheduling success rate
        pod_success_rate = len(self.scheduled_pods) / len(self.pods) if self.pods else 0
        
        # Calculate step efficiency reward (fewer steps is better)
        # Ideally, each Pod only needs one step to schedule
        ideal_steps = len(self.pods)
        actual_steps = self.current_pod_idx + self.round_count * len(self.pods)
        # Avoid division by zero
        if ideal_steps > 0:
            step_efficiency = ideal_steps / max(actual_steps, ideal_steps)
        else:
            step_efficiency = 1.0
        
        # Weighted combination reward
        # GPU allocation rate has highest weight, Pod success rate and step efficiency have lower weights
        gpu_weight = 100.0     # Reduce weight to balance with pod_weight
        pod_weight = 100.0     # Pod success rate weight (increased weight)
        step_weight = 20.0     # Increase step efficiency weight
        
        # Round penalty
        round_penalty = 0.0
        if self.round_count > 1:
            # For max_rounds=1 case, if second round is used should give severe penalty
            # But actually if max_rounds=1, should not enter second round
            # Each additional round increases penalty (non-linear growth)
            round_penalty = (self.round_count - 1) * self.round_penalty
        
        total_reward = (
            gpu_weight * gpu_allocation_rate +
            pod_weight * pod_success_rate +
            step_weight * step_efficiency -
            round_penalty
        )
        
        # Record components for debugging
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
        """Get additional information about current state.
        
        Args:
            force_termination: Whether forced termination due to maximum consecutive ineffective round limit
            max_rounds_reached: Whether termination due to maximum round limit reached (newly added)
            
        Returns:
            Dict: Additional information dictionary
        """
        # Calculate metrics
        gpu_allocation_rate = calculate_gpu_allocation_rate(self.nodes)
        pod_success_rate = len(self.scheduled_pods) / len(self.pods) if self.pods else 0
        
        # Count resource usage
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
            'force_terminated': force_termination,  # Whether forced termination due to maximum consecutive ineffective rounds
            'max_rounds_reached': max_rounds_reached,  # Whether termination due to maximum round limit (newly added)
            # Skip action detailed statistics
            'strategic_skip_count': self.strategic_skip_count,
            'forced_skip_count': self.forced_skip_count,
            'total_skip_count': self.total_skip_count
        }
        
        # If reward component information exists, add it too
        if hasattr(self, '_reward_components'):
            info['reward_components'] = self._reward_components
        
        return info
    
    def clone(self) -> 'StaticCluster':
        """Create deep copy of current cluster state.
        
        Returns:
            StaticCluster: Deep copy of cluster state
        """
        return deepcopy(self)