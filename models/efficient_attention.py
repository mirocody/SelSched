"""Efficient attention mechanism implementation for K8s scheduling reinforcement learning in large-scale node environments.

Path: simplified_scheduler/models/efficient_attention.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List, Optional, Any, Union


class LinearAttentionPooling(nn.Module):
    """Linear complexity attention pooling layer, optimized for large-scale node environments.
    
    This module uses linear attention mechanism to efficiently process large numbers of nodes, 
    with O(n) complexity instead of O(n²) for standard attention.
    Particularly focuses on the association between current Pod and various nodes for scheduling decisions.
    
    Attributes:
        hidden_dim: Hidden layer dimension
        pod_dim: Pod feature dimension
        heads: Number of attention heads
        dropout: Dropout ratio
    """
    
    def __init__(self, 
                hidden_dim: int, 
                pod_dim: Optional[int] = None, 
                heads: int = 4, 
                dropout: float = 0.1):
        """Initialize the linear attention pooling layer.
        
        Args:
            hidden_dim: Hidden layer dimension
            pod_dim: Pod feature dimension for conditional attention, defaults to None
            heads: Number of attention heads, defaults to 4
            dropout: Dropout ratio, defaults to 0.1
        """
        super(LinearAttentionPooling, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        assert self.head_dim * heads == hidden_dim, "hidden_dim must be divisible by heads"
        
        # Linear transformation layers
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        
        # Add conditional attention if Pod features are present
        self.has_pod_context = pod_dim is not None
        if self.has_pod_context:
            # Pod context conditional attention
            self.pod_context_layer = nn.Linear(pod_dim, hidden_dim)
            # Fix: Adjust context_gate to match head_dim instead of hidden_dim
            self.context_gate = nn.Linear(self.head_dim, self.head_dim)
        
        # Output projection layer
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Node importance scoring
        self.node_importance = nn.Linear(hidden_dim, 1)
    
    def _kernel_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Feature mapping function for linear attention computation.
        
        Uses ReLU + normalization as a simple and efficient kernel function.
        
        Args:
            x: Input tensor [batch_size, seq_len, hidden_dim]
            
        Returns:
            torch.Tensor: Mapped features [batch_size, seq_len, hidden_dim]
        """
        # Use simple ReLU as kernel function, then L2 normalization
        return F.normalize(F.relu(x), p=2, dim=-1)
    
    def forward(self, 
               nodes: torch.Tensor, 
               pod_context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward propagation.
        
        Args:
            nodes: Node features [batch_size, num_nodes, hidden_dim]
            pod_context: Optional Pod context features [batch_size, pod_dim]
            
        Returns:
            torch.Tensor: Aggregated features [batch_size, hidden_dim]
        """
        # Input shape: [batch_size, num_nodes, hidden_dim]
        batch_size, num_nodes, _ = nodes.shape
        
        if num_nodes == 0:
            # Handle edge case: no nodes
            return torch.zeros((batch_size, self.hidden_dim), device=nodes.device)
        
        # Apply linear transformations
        q = self.query(nodes)
        k = self.key(nodes)
        v = self.value(nodes)
        
        # Reshape to multi-head format
        q = q.view(batch_size, num_nodes, self.heads, self.head_dim)
        k = k.view(batch_size, num_nodes, self.heads, self.head_dim)
        v = v.view(batch_size, num_nodes, self.heads, self.head_dim)
        
        # Apply feature mapping function - key to linear attention
        q_prime = self._kernel_feature_map(q)
        k_prime = self._kernel_feature_map(k)
        
        # Adjust to [batch_size, heads, num_nodes, head_dim]
        q_prime = q_prime.permute(0, 2, 1, 3)
        k_prime = k_prime.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        
        # Safety handling: ensure no NaN or inf values
        q_prime = torch.nan_to_num(q_prime)
        k_prime = torch.nan_to_num(k_prime)
        
        # Compute K^T·V -> [batch_size, heads, head_dim, head_dim]
        kv = torch.matmul(k_prime.transpose(-2, -1), v)
        
        # Compute Q·(K^T·V) -> [batch_size, heads, num_nodes, head_dim]
        attn_output = torch.matmul(q_prime, kv)
        
        # Apply Pod context condition if available
        if self.has_pod_context and pod_context is not None:
            try:
                # Transform Pod context
                pod_features = self.pod_context_layer(pod_context).unsqueeze(1)  # [batch_size, 1, hidden_dim]
                pod_features = pod_features.expand(-1, num_nodes, -1)  # [batch_size, num_nodes, hidden_dim]
                pod_features = pod_features.view(batch_size, num_nodes, self.heads, self.head_dim)
                pod_features = pod_features.permute(0, 2, 1, 3)  # [batch_size, heads, num_nodes, head_dim]
                
                # Generate attention gating - use flat form to avoid dimension issues
                pod_features_flat = pod_features.reshape(-1, self.head_dim)
                gate_flat = torch.sigmoid(self.context_gate(pod_features_flat))
                gate = gate_flat.view(batch_size, self.heads, num_nodes, self.head_dim)
                
                # Apply gating
                attn_output = attn_output * gate
            except Exception as e:
                print(f"Pod context processing error, skipping: {str(e)}")
        
        # Restore shape and merge multi-heads
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()  # [batch_size, num_nodes, heads, head_dim]
        attn_output = attn_output.view(batch_size, num_nodes, self.hidden_dim)
        
        # Calculate node importance for final aggregation
        node_weights = torch.softmax(self.node_importance(attn_output), dim=1)  # [batch_size, num_nodes, 1]
        
        # Weighted aggregation
        pooled = torch.sum(attn_output * node_weights, dim=1)  # [batch_size, hidden_dim]
        
        # Output projection
        pooled = self.output_projection(pooled)
        pooled = self.dropout(pooled)
        
        # Global pooling features
        global_pooled = torch.mean(nodes, dim=1)  # [batch_size, hidden_dim]
        
        # Residual connection and layer normalization
        final_output = self.layer_norm(pooled + global_pooled)
        
        return final_output


class EfficientNodeAttention(nn.Module):
    """Efficient node attention module for large-scale K8s scheduling environments.
    
    Handles large numbers of nodes through partial attention and grouping mechanisms,
    avoiding the O(n²) complexity of standard multi-head attention.
    
    Attributes:
        node_feat_dim: Node feature dimension
        hidden_dim: Hidden layer dimension
        num_groups: Number of groups, reduces complexity through grouping
        dropout: Dropout ratio
    """
    
    def __init__(self, 
                node_feat_dim: int, 
                hidden_dim: int, 
                num_groups: int = 4, 
                dropout: float = 0.1):
        """Initialize the efficient node attention module.
        
        Args:
            node_feat_dim: Node feature dimension
            hidden_dim: Hidden layer dimension
            num_groups: Number of groups, defaults to 4
            dropout: Dropout ratio, defaults to 0.1
        """
        super(EfficientNodeAttention, self).__init__()
        
        self.node_feat_dim = node_feat_dim
        self.hidden_dim = hidden_dim
        self.num_groups = num_groups
        self.group_dim = hidden_dim // num_groups
        
        # Feature transformation layer
        self.input_transform = nn.Linear(node_feat_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Grouped self-attention - ensure each group's Linear attention handles correct feature dimensions
        self.group_attentions = nn.ModuleList([
            LinearAttentionPooling(hidden_dim=self.group_dim, dropout=dropout)
            for _ in range(num_groups)
        ])
        
        # Output layer
        self.output_transform = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        """Forward propagation.
        
        Args:
            nodes: Node features [batch_size, num_nodes, node_feat_dim]
            
        Returns:
            torch.Tensor: Node representation [batch_size, hidden_dim]
        """
        batch_size, num_nodes, _ = nodes.shape
        
        # Feature transformation
        x = self.input_transform(nodes)  # [batch_size, num_nodes, hidden_dim]
        x = F.relu(x)
        x = self.dropout(x)
        
        # Split into multiple groups
        group_size = self.hidden_dim // self.num_groups
        node_groups = torch.split(x, group_size, dim=-1)
        
        # Apply linear attention to each group, then merge results
        group_outputs = []
        for i, group in enumerate(node_groups):
            group_output = self.group_attentions[i](group)
            group_outputs.append(group_output)
        
        # Merge group outputs
        combined = torch.cat(group_outputs, dim=-1)  # [batch_size, hidden_dim]
        
        # Output transformation
        output = self.output_transform(combined)
        
        # Global pooling for residual connection
        global_pooled = torch.mean(x, dim=1)  # [batch_size, hidden_dim]
        
        # Residual connection and layer normalization
        output = self.layer_norm(output + global_pooled)
        
        return output