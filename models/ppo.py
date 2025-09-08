"""PPO algorithm implementation with action masking for K8s scheduling reinforcement learning.
Fixed dimension mismatch issues when handling large-scale training data.

Path: simplified_scheduler/models/ppo.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Tuple, List, Optional, Union, Any
from collections import deque

from models.networks import ActorNetwork, CriticNetwork


class PPOMemory:
    """PPO experience replay buffer for storing training data.
    
    Attributes:
        states: List of states
        actions: List of actions
        action_masks: List of action masks
        probs: List of action probabilities
        rewards: List of rewards
        dones: List of termination flags
        values: List of state value estimates
        batch_size: Training batch size
    """
    
    def __init__(self, batch_size: int = 32):
        """Initialize PPO experience replay buffer.
        
        Args:
            batch_size: Training batch size, default is 32
        """
        self.states = {'current_pod': [], 'nodes': []}
        self.actions = []
        self.action_masks = []
        self.probs = []
        self.rewards = []
        self.dones = []
        self.values = []
        
        self.batch_size = batch_size
    
    def store(self,
             state: Dict[str, np.ndarray],
             action: int,
             action_mask: np.ndarray,
             prob: float,
             reward: float,
             done: bool,
             value: float):
        """Store experience data.
        
        Args:
            state: State dictionary containing 'current_pod' and 'nodes'
            action: Action (node index)
            action_mask: Action mask
            prob: Action probability
            reward: Reward
            done: Whether terminated
            value: State value estimate
        """
        self.states['current_pod'].append(state['current_pod'])
        self.states['nodes'].append(state['nodes'])
        self.actions.append(action)
        self.action_masks.append(action_mask)
        self.probs.append(prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)
    
    def clear(self):
        """Clear the buffer."""
        self.states = {'current_pod': [], 'nodes': []}
        self.actions = []
        self.action_masks = []
        self.probs = []
        self.rewards = []
        self.dones = []
        self.values = []
    
    def generate_batches(self, device: torch.device) -> List[Dict[str, Union[torch.Tensor, np.ndarray]]]:
        """Generate training batches.
        
        Args:
            device: Computing device
            
        Returns:
            List[Dict[str, torch.Tensor]]: List of training batches
        """
        n_states = len(self.actions)
        batch_starts = np.arange(0, n_states, self.batch_size)
        indices = np.arange(n_states)
        np.random.shuffle(indices)
        batches = [indices[i:i+self.batch_size] for i in batch_starts]
        
        batches_dict = []
        for batch_indices in batches:
            batch_dict = {
                'current_pod': torch.FloatTensor(np.array(self.states['current_pod'])[batch_indices]).to(device),
                'nodes': torch.FloatTensor(np.array(self.states['nodes'])[batch_indices]).to(device),
                'actions': torch.LongTensor(np.array(self.actions)[batch_indices]).to(device),
                'action_masks': torch.FloatTensor(np.array(self.action_masks)[batch_indices]).to(device),
                'old_probs': torch.FloatTensor(np.array(self.probs)[batch_indices]).to(device),
                'rewards': torch.FloatTensor(np.array(self.rewards)[batch_indices]).to(device),
                'dones': torch.FloatTensor(np.array(self.dones)[batch_indices]).to(device),
                'values': torch.FloatTensor(np.array(self.values)[batch_indices]).to(device),
                'indices': batch_indices  # Add index information for correct advantage and return retrieval
            }
            batches_dict.append(batch_dict)
            
        return batches_dict


class PPOAgent:
    """PPO reinforcement learning agent with action masking for K8s scheduling.
    
    Attributes:
        actor: Actor network
        critic: Critic network
        actor_optimizer: Actor optimizer
        critic_optimizer: Critic optimizer
        memory: Experience replay buffer
        gamma: Discount factor
        gae_lambda: GAE smoothing parameter
        policy_clip: PPO clipping parameter
        value_coef: Value loss coefficient
        entropy_coef: Entropy loss coefficient
        update_epochs: Number of PPO updates per batch
        device: Computing device
    """
    
    def __init__(self,
                action_dim: int,
                node_feat_dim: int = 9,
                pod_feat_dim: int = 3,
                hidden_dim: int = 64,
                use_attention: bool = True,
                lr_actor: float = 0.0003,
                lr_critic: float = 0.0003,
                gamma: float = 0.99,
                gae_lambda: float = 0.95,
                policy_clip: float = 0.2,
                value_coef: float = 0.5,
                entropy_coef: float = 0.01,
                update_epochs: int = 4,
                batch_size: int = 32,
                device: Union[str, torch.device] = 'cpu'):
        """Initialize PPO agent.
        
        Args:
            action_dim: Action space dimension
            node_feat_dim: Node feature dimension, default is 9
            pod_feat_dim: Pod feature dimension, default is 3
            hidden_dim: Hidden layer dimension, default is 64
            lr_actor: Actor learning rate, default is 0.0003
            lr_critic: Critic learning rate, default is 0.0003
            gamma: Discount factor, default is 0.99
            gae_lambda: GAE smoothing parameter, default is 0.95
            policy_clip: PPO clipping parameter, default is 0.2
            value_coef: Value loss coefficient, default is 0.5
            entropy_coef: Entropy loss coefficient, default is 0.01
            update_epochs: Number of PPO updates per batch, default is 4
            batch_size: Training batch size, default is 32
            device: Computing device, default is 'cpu'
        """
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.policy_clip = policy_clip
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.update_epochs = update_epochs
        
        # Set device
        self.device = torch.device(device) if isinstance(device, str) else device
        
        # Initialize networks
        self.actor = ActorNetwork(
            node_feat_dim=node_feat_dim,
            pod_feat_dim=pod_feat_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            use_attention=use_attention  
        ).to(self.device)
        
        self.critic = CriticNetwork(
            node_feat_dim=node_feat_dim,
            pod_feat_dim=pod_feat_dim,
            hidden_dim=hidden_dim,
            use_attention=use_attention  
        ).to(self.device)
        
        # Initialize optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # Initialize memory
        self.memory = PPOMemory(batch_size)
        
        # Training metrics
        self.training_stats = {
            'actor_losses': [],
            'critic_losses': [],
            'entropy': [],
            'total_losses': []
        }
    
    def select_action(self, 
                    state: Dict[str, np.ndarray], 
                    evaluate: bool = False) -> Tuple[int, float, float]:
        """Select action.
        
        Args:
            state: State dictionary containing 'current_pod', 'nodes' and 'action_mask'
            evaluate: Whether in evaluation mode, default is False
            
        Returns:
            Tuple[int, float, float]: (selected action, action probability, state value)
        """
        # Prepare inputs
        current_pod = torch.FloatTensor(state['current_pod']).unsqueeze(0).to(self.device)
        nodes = torch.FloatTensor(state['nodes']).unsqueeze(0).to(self.device)
        action_mask = torch.FloatTensor(state['action_mask']).unsqueeze(0).to(self.device)
        
        # Forward pass
        with torch.no_grad():
            # Get action probability distribution
            probs, _ = self.actor(current_pod, nodes, action_mask)
            # Get state value
            value = self.critic(current_pod, nodes)
            
            # Handle NaN or extreme values in probs for stable softmax
            probs = torch.nan_to_num(probs, nan=1e-6, posinf=1.0, neginf=0.0)
            
            # Select action
            if evaluate:
                # Deterministic policy (select highest probability action)
                # But only consider valid actions
                masked_probs = probs.clone()
                masked_probs[action_mask == 0] = -float('inf')  # Set invalid action probabilities to negative infinity
                action = torch.argmax(masked_probs, dim=1).item()
            else:
                # Randomly sample valid actions
                # Ensure invalid action probabilities are 0 before creating distribution
                masked_probs = probs * action_mask
                # Check if there are available actions
                valid_actions = action_mask.sum()
                if valid_actions == 0:
                    # If no available actions, select first action (will be rejected by environment)
                    action = 0
                else:
                    # Renormalize probabilities
                    masked_probs = masked_probs / (masked_probs.sum(dim=1, keepdim=True) + 1e-10)
                    # Ensure no NaN
                    masked_probs = torch.nan_to_num(masked_probs, nan=0.0)
                    # If still invalid after normalization, use uniform distribution
                    if masked_probs.sum() == 0:
                        masked_probs = action_mask / action_mask.sum()
                    dist = torch.distributions.Categorical(masked_probs)
                    action = dist.sample().item()
            
            # Get action probability
            action_prob = probs[0, action].item()
        
        return action, action_prob, value.item()
    
    def calculate_advantages_and_returns(self, 
                                        rewards: List[float], 
                                        values: List[float], 
                                        dones: List[bool],
                                        next_value: float) -> Tuple[List[float], List[float]]:
        """Calculate advantages and returns.
        
        Use Generalized Advantage Estimation (GAE) to calculate advantages.
        
        Args:
            rewards: List of rewards
            values: List of value estimates
            dones: List of termination flags
            next_value: Value estimate of the last state
            
        Returns:
            Tuple[List[float], List[float]]: (advantages, returns)
        """
        advantages = []
        returns = []
        gae = 0
        
        # Calculate backwards
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value_t = next_value
            else:
                next_value_t = values[t + 1]
                
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value_t * next_non_terminal - values[t]
            
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
            
        return advantages, returns
    
    def update(self) -> Dict[str, float]:
        """Update policy and value networks.
        
        Returns:
            Dict[str, float]: Training statistics
        """
        # If not enough data for update
        if len(self.memory.actions) == 0:
            return {
                'actor_loss': 0,
                'critic_loss': 0,
                'entropy': 0,
                'total_loss': 0
            }
        
        # Calculate advantages and returns
        # Assume next state value of terminal state is 0
        next_value = 0
        advantages, returns = self.calculate_advantages_and_returns(
            self.memory.rewards,
            self.memory.values,
            self.memory.dones,
            next_value
        )
        
        # Convert advantages and returns to numpy arrays for easier processing
        advantages_np = np.array(advantages)
        returns_np = np.array(returns)
        
        # Generate training batches
        batches = self.memory.generate_batches(self.device)
        
        # Training statistics
        actor_losses = []
        critic_losses = []
        entropies = []
        total_losses = []
        
        # Multiple update epochs
        for _ in range(self.update_epochs):
            for batch in batches:
                # Prepare data
                current_pod = batch['current_pod']
                nodes = batch['nodes']
                actions = batch['actions']
                action_masks = batch['action_masks']
                old_probs = batch['old_probs']
                
                # Use batch indices to get corresponding advantages and returns
                batch_indices = batch.get('indices', [])
                
                # Ensure we have correct indices
                if len(batch_indices) > 0:
                    advantages_batch = torch.FloatTensor(advantages_np[batch_indices]).to(self.device)
                    returns_batch = torch.FloatTensor(returns_np[batch_indices]).to(self.device)
                else:
                    # If no index information (this shouldn't happen), use entire dataset
                    advantages_batch = torch.FloatTensor(advantages_np).to(self.device)
                    returns_batch = torch.FloatTensor(returns_np).to(self.device)
                
                # Recalculate action probabilities
                probs, _ = self.actor(current_pod, nodes, action_masks)
                
                # Extract probability of selected actions
                dist = torch.distributions.Categorical(probs)
                new_probs = dist.log_prob(actions).exp()
                
                # Calculate probability ratio
                prob_ratio = new_probs / (old_probs + 1e-10)
                
                # Calculate PPO clipping objective
                weighted_advantages = advantages_batch
                surrogate1 = prob_ratio * weighted_advantages
                surrogate2 = torch.clamp(prob_ratio, 1.0 - self.policy_clip, 1.0 + self.policy_clip) * weighted_advantages
                actor_loss = -torch.min(surrogate1, surrogate2).mean()
                
                # Calculate value loss
                values = self.critic(current_pod, nodes).squeeze()
                critic_loss = F.mse_loss(values, returns_batch)
                
                # Calculate entropy loss
                entropy_loss = -dist.entropy().mean()
                
                # Calculate total loss
                total_loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * entropy_loss
                
                # Backpropagation
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_loss.backward()
                
                # Update network parameters
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                
                # Record losses
                actor_losses.append(actor_loss.item())
                critic_losses.append(critic_loss.item())
                entropies.append(-entropy_loss.item())  # Take negative to make it positive
                total_losses.append(total_loss.item())
        
        # Clear memory after update
        self.memory.clear()
        
        # Calculate average losses
        avg_actor_loss = np.mean(actor_losses)
        avg_critic_loss = np.mean(critic_losses)
        avg_entropy = np.mean(entropies)
        avg_total_loss = np.mean(total_losses)
        
        # Record training statistics
        self.training_stats['actor_losses'].append(avg_actor_loss)
        self.training_stats['critic_losses'].append(avg_critic_loss)
        self.training_stats['entropy'].append(avg_entropy)
        self.training_stats['total_losses'].append(avg_total_loss)
        
        return {
            'actor_loss': avg_actor_loss,
            'critic_loss': avg_critic_loss,
            'entropy': avg_entropy,
            'total_loss': avg_total_loss
        }
    
    def save(self, path: str):
        """Save model.
        
        Args:
            path: Save path
        """
        checkpoint = {
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'training_stats': self.training_stats
        }
        torch.save(checkpoint, path)
    
    def load(self, path: str):
        """Load model.
        
        Args:
            path: Model path
        """
        try:
            # First try loading with higher compatibility
            import pickle
            checkpoint = torch.load(path, map_location=self.device, weights_only=False, pickle_module=pickle)
        except:
            # If failed, load without weights_only parameter
            checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        
        if 'training_stats' in checkpoint:
            self.training_stats = checkpoint['training_stats']