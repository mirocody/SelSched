# models/networks.py
"""Neural network model definitions for K8s scheduling reinforcement learning with attention mechanism ablation support.

Path: simplified_scheduler/models/networks.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List, Optional, Union, Any

from models.efficient_attention import LinearAttentionPooling, EfficientNodeAttention


class PodEncoder(nn.Module):
    """Pod feature encoder.
    
    Encodes a 3-dimensional Pod feature vector into a higher-dimensional embedding representation.
    
    Attributes:
        input_dim: Input feature dimension (default 3)
        hidden_dim: Hidden layer dimension
        output_dim: Output feature dimension
    """
    
    def __init__(self, input_dim: int = 3, hidden_dim: int = 16, output_dim: int = 32):
        """Initialize Pod encoder.
        
        Args:
            input_dim: Input feature dimension, default 3 [gpu, cpu, memory]
            hidden_dim: Hidden layer dimension, default 16
            output_dim: Output feature dimension, default 32
        """
        super(PodEncoder, self).__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Pod feature vector [batch_size, input_dim]
            
        Returns:
            torch.Tensor: Pod embedding representation [batch_size, output_dim]
        """
        return self.model(x)


class NodeEncoder(nn.Module):
    """Node feature encoder.
    
    Encodes a 9-dimensional node feature vector into a higher-dimensional embedding representation.
    All nodes share the same encoder weights.
    
    Attributes:
        input_dim: Input feature dimension (default 9)
        hidden_dim: Hidden layer dimension
        output_dim: Output feature dimension
    """
    
    def __init__(self, input_dim: int = 9, hidden_dim: int = 32, output_dim: int = 64):
        """Initialize node encoder.
        
        Args:
            input_dim: Input feature dimension, default 9
            hidden_dim: Hidden layer dimension, default 32
            output_dim: Output feature dimension, default 64
        """
        super(NodeEncoder, self).__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node feature vector [batch_size, num_nodes, input_dim]
            
        Returns:
            torch.Tensor: Node embedding representation [batch_size, num_nodes, output_dim]
        """
        batch_size, num_nodes, _ = x.shape
        
        # Reshape to [batch_size * num_nodes, input_dim] for batch processing
        x_flat = x.view(batch_size * num_nodes, -1)
        
        # Apply encoder
        encoded = self.model(x_flat)
        
        # Reshape back to [batch_size, num_nodes, output_dim]
        return encoded.view(batch_size, num_nodes, -1)


class GlobalPooling(nn.Module):
    """Global pooling layer.
    
    Aggregates multiple node features into a single global feature.
    
    Attributes:
        pooling_type: Pooling type, can be 'mean', 'max', or 'attention'
    """
    
    def __init__(self, pooling_type: str = 'mean'):
        """Initialize global pooling layer.
        
        Args:
            pooling_type: Pooling type, default 'mean'
        """
        super(GlobalPooling, self).__init__()
        self.pooling_type = pooling_type
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features [batch_size, num_nodes, feature_dim]
            
        Returns:
            torch.Tensor: Global features [batch_size, feature_dim]
        """
        if self.pooling_type == 'mean':
            return torch.mean(x, dim=1)
        elif self.pooling_type == 'max':
            return torch.max(x, dim=1)[0]
        elif self.pooling_type == 'sum':
            return torch.sum(x, dim=1)
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling_type}")


class ActorNetwork(nn.Module):
    """Actor network (policy network).
    
    Generates action probability distributions. Supports configurable attention mechanism usage.
    
    Attributes:
        node_encoder: Node feature encoder
        pod_encoder: Pod feature encoder
        attention_pooling: Efficient attention pooling layer (optional)
        global_pooling: Global pooling layer (fallback)
        fusion_network: Feature fusion network
        policy_head: Policy output layer
        use_attention: Whether to use attention mechanism
    """
    
    def __init__(self, 
                node_feat_dim: int = 9, 
                pod_feat_dim: int = 3, 
                action_dim: int = 10, 
                hidden_dim: int = 64,
                use_attention: bool = True):  # New parameter
        """Initialize Actor network.
        
        Args:
            node_feat_dim: Node feature dimension, default 9
            pod_feat_dim: Pod feature dimension, default 3
            action_dim: Action space dimension, default 10
            hidden_dim: Hidden layer dimension, default 64
            use_attention: Whether to use attention mechanism, default True
        """
        super(ActorNetwork, self).__init__()
        
        # Feature encoders
        self.node_encoder = NodeEncoder(
            input_dim=node_feat_dim, 
            hidden_dim=hidden_dim // 2, 
            output_dim=hidden_dim
        )
        
        self.pod_encoder = PodEncoder(
            input_dim=pod_feat_dim, 
            hidden_dim=hidden_dim // 4, 
            output_dim=hidden_dim // 2
        )
        
        # Control whether to use attention
        self.use_attention = use_attention
        
        if use_attention:
            # Efficient attention pooling layer
            self.attention_pooling = LinearAttentionPooling(
                hidden_dim=hidden_dim,
                pod_dim=hidden_dim // 2,  # Using Pod feature dimension
                heads=4,
                dropout=0.1
            )
        else:
            # Use simple global pooling
            self.global_pooling = GlobalPooling('mean')
        
        # Feature fusion network
        fusion_input_dim = hidden_dim + hidden_dim // 2  # Global node features + Pod features
        
        self.fusion_network = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Policy output layer
        self.policy_head = nn.Linear(hidden_dim // 2, action_dim)
    
    def forward(self, 
               current_pod: torch.Tensor, 
               nodes: torch.Tensor, 
               action_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            current_pod: Current Pod features [batch_size, pod_feat_dim]
            nodes: Node features [batch_size, num_nodes, node_feat_dim]
            action_mask: Action mask [batch_size, action_dim], optional
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (action probability distribution, action logits)
        """
        # Encode Pod features
        pod_encoding = self.pod_encoder(current_pod)  # [batch_size, hidden_dim//2]
        
        # Encode node features
        node_encodings = self.node_encoder(nodes)  # [batch_size, num_nodes, hidden_dim]
        
        # Aggregate node features
        if self.use_attention:
            # Use attention mechanism, considering Pod context
            global_node_features = self.attention_pooling(node_encodings, pod_encoding)
        else:
            # Use simple pooling
            global_node_features = self.global_pooling(node_encodings)
        
        # Fuse Pod features and global node features
        combined = torch.cat([pod_encoding, global_node_features], dim=1)  # [batch_size, fusion_input_dim]
        
        # Feature fusion
        fusion = self.fusion_network(combined)  # [batch_size, hidden_dim//2]
        
        # Compute action logits
        logits = self.policy_head(fusion)  # [batch_size, action_dim]
        
        # Apply action mask
        if action_mask is not None:
            # Set infeasible action logits to negative infinity (or a very large negative number)
            masked_logits = logits - (1 - action_mask) * 1e9
        else:
            masked_logits = logits
        
        # Compute probability distribution
        probs = F.softmax(masked_logits, dim=-1)
        
        return probs, logits


class CriticNetwork(nn.Module):
    """Critic network (value network).
    
    Evaluates state value. Supports choice of using attention mechanism.
    
    Attributes:
        node_encoder: Node feature encoder
        pod_encoder: Pod feature encoder
        attention_pooling: Efficient attention pooling layer (optional)
        global_pooling: Global pooling layer (fallback)
        fusion_network: Feature fusion network
        value_head: Value output layer
        use_attention: Whether to use attention mechanism
    """
    
    def __init__(self, 
                node_feat_dim: int = 9, 
                pod_feat_dim: int = 3, 
                hidden_dim: int = 64,
                use_attention: bool = True):  # New parameter
        """Initialize Critic network.
        
        Args:
            node_feat_dim: Node feature dimension, default 9
            pod_feat_dim: Pod feature dimension, default 3
            hidden_dim: Hidden layer dimension, default 64
            use_attention: Whether to use attention mechanism, default True
        """
        super(CriticNetwork, self).__init__()
        
        # Feature encoders (shares structure with Actor but not weights)
        self.node_encoder = NodeEncoder(
            input_dim=node_feat_dim, 
            hidden_dim=hidden_dim // 2, 
            output_dim=hidden_dim
        )
        
        self.pod_encoder = PodEncoder(
            input_dim=pod_feat_dim, 
            hidden_dim=hidden_dim // 4, 
            output_dim=hidden_dim // 2
        )
        
        # Control whether to use attention
        self.use_attention = use_attention
        
        if use_attention:
            # Efficient attention pooling layer
            self.attention_pooling = LinearAttentionPooling(
                hidden_dim=hidden_dim,
                pod_dim=hidden_dim // 2,  # Using Pod feature dimension
                heads=4,
                dropout=0.1
            )
        else:
            # Use simple global pooling
            self.global_pooling = GlobalPooling('mean')
        
        # Feature fusion network
        fusion_input_dim = hidden_dim + hidden_dim // 2  # Global node features + Pod features
        
        self.fusion_network = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Value output layer
        self.value_head = nn.Linear(hidden_dim // 2, 1)
    
    def forward(self, current_pod: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            current_pod: Current Pod features [batch_size, pod_feat_dim]
            nodes: Node features [batch_size, num_nodes, node_feat_dim]
            
        Returns:
            torch.Tensor: State value [batch_size, 1]
        """
        # Encode Pod features
        pod_encoding = self.pod_encoder(current_pod)  # [batch_size, hidden_dim//2]
        
        # Encode node features
        node_encodings = self.node_encoder(nodes)  # [batch_size, num_nodes, hidden_dim]
        
        # Aggregate node features
        if self.use_attention:
            # Use attention mechanism, considering Pod context
            global_node_features = self.attention_pooling(node_encodings, pod_encoding)
        else:
            # Use simple pooling
            global_node_features = self.global_pooling(node_encodings)
        
        # Fuse Pod features and global node features
        combined = torch.cat([pod_encoding, global_node_features], dim=1)  # [batch_size, fusion_input_dim]
        
        # Feature fusion
        fusion = self.fusion_network(combined)  # [batch_size, hidden_dim//2]
        
        # Compute state value
        value = self.value_head(fusion)  # [batch_size, 1]
        
        return value