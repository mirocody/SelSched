# models/networks.py
"""神经网络模型定义，用于K8s调度强化学习，支持注意力机制消融。

Path: simplified_scheduler/models/networks.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List, Optional, Union, Any

from models.efficient_attention import LinearAttentionPooling, EfficientNodeAttention


class PodEncoder(nn.Module):
    """Pod特征编码器。
    
    将Pod的3维特征向量编码为更高维的嵌入表示。
    
    属性:
        input_dim: 输入特征维度 (默认为3)
        hidden_dim: 隐藏层维度
        output_dim: 输出特征维度
    """
    
    def __init__(self, input_dim: int = 3, hidden_dim: int = 16, output_dim: int = 32):
        """初始化Pod编码器。
        
        参数:
            input_dim: 输入特征维度，默认为3 [gpu, cpu, memory]
            hidden_dim: 隐藏层维度，默认为16
            output_dim: 输出特征维度，默认为32
        """
        super(PodEncoder, self).__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。
        
        参数:
            x: Pod特征向量 [batch_size, input_dim]
            
        返回:
            torch.Tensor: Pod嵌入表示 [batch_size, output_dim]
        """
        return self.model(x)


class NodeEncoder(nn.Module):
    """节点特征编码器。
    
    将节点的9维特征向量编码为更高维的嵌入表示。
    所有节点共享相同的编码器权重。
    
    属性:
        input_dim: 输入特征维度 (默认为9)
        hidden_dim: 隐藏层维度
        output_dim: 输出特征维度
    """
    
    def __init__(self, input_dim: int = 9, hidden_dim: int = 32, output_dim: int = 64):
        """初始化节点编码器。
        
        参数:
            input_dim: 输入特征维度，默认为9
            hidden_dim: 隐藏层维度，默认为32
            output_dim: 输出特征维度，默认为64
        """
        super(NodeEncoder, self).__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。
        
        参数:
            x: 节点特征向量 [batch_size, num_nodes, input_dim]
            
        返回:
            torch.Tensor: 节点嵌入表示 [batch_size, num_nodes, output_dim]
        """
        batch_size, num_nodes, _ = x.shape
        
        # 重塑为[batch_size * num_nodes, input_dim]以便批量处理
        x_flat = x.view(batch_size * num_nodes, -1)
        
        # 应用编码器
        encoded = self.model(x_flat)
        
        # 重塑回[batch_size, num_nodes, output_dim]
        return encoded.view(batch_size, num_nodes, -1)


class GlobalPooling(nn.Module):
    """全局池化层。
    
    将多个节点特征聚合为一个全局特征。
    
    属性:
        pooling_type: 池化类型，可以是'mean', 'max', 或'attention'
    """
    
    def __init__(self, pooling_type: str = 'mean'):
        """初始化全局池化层。
        
        参数:
            pooling_type: 池化类型，默认为'mean'
        """
        super(GlobalPooling, self).__init__()
        self.pooling_type = pooling_type
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。
        
        参数:
            x: 节点特征 [batch_size, num_nodes, feature_dim]
            
        返回:
            torch.Tensor: 全局特征 [batch_size, feature_dim]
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
    """Actor网络（策略网络）。
    
    生成动作概率分布。支持选择是否使用注意力机制。
    
    属性:
        node_encoder: 节点特征编码器
        pod_encoder: Pod特征编码器
        attention_pooling: 高效注意力池化层（可选）
        global_pooling: 全局池化层（备用）
        fusion_network: 特征融合网络
        policy_head: 策略输出层
        use_attention: 是否使用注意力机制
    """
    
    def __init__(self, 
                node_feat_dim: int = 9, 
                pod_feat_dim: int = 3, 
                action_dim: int = 10, 
                hidden_dim: int = 64,
                use_attention: bool = True):  # 新增参数
        """初始化Actor网络。
        
        参数:
            node_feat_dim: 节点特征维度，默认为9
            pod_feat_dim: Pod特征维度，默认为3
            action_dim: 动作空间维度，默认为10
            hidden_dim: 隐藏层维度，默认为64
            use_attention: 是否使用注意力机制，默认为True
        """
        super(ActorNetwork, self).__init__()
        
        # 特征编码器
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
        
        # 控制是否使用注意力
        self.use_attention = use_attention
        
        if use_attention:
            # 高效注意力池化层
            self.attention_pooling = LinearAttentionPooling(
                hidden_dim=hidden_dim,
                pod_dim=hidden_dim // 2,  # 使用Pod特征维度
                heads=4,
                dropout=0.1
            )
        else:
            # 使用简单的全局池化
            self.global_pooling = GlobalPooling('mean')
        
        # 特征融合网络
        fusion_input_dim = hidden_dim + hidden_dim // 2  # 节点全局特征 + Pod特征
        
        self.fusion_network = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # 策略输出层
        self.policy_head = nn.Linear(hidden_dim // 2, action_dim)
    
    def forward(self, 
               current_pod: torch.Tensor, 
               nodes: torch.Tensor, 
               action_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播。
        
        参数:
            current_pod: 当前Pod特征 [batch_size, pod_feat_dim]
            nodes: 节点特征 [batch_size, num_nodes, node_feat_dim]
            action_mask: 动作掩码 [batch_size, action_dim]，可选
            
        返回:
            Tuple[torch.Tensor, torch.Tensor]: (动作概率分布, 动作logits)
        """
        # 编码Pod特征
        pod_encoding = self.pod_encoder(current_pod)  # [batch_size, hidden_dim//2]
        
        # 编码节点特征
        node_encodings = self.node_encoder(nodes)  # [batch_size, num_nodes, hidden_dim]
        
        # 聚合节点特征
        if self.use_attention:
            # 使用注意力机制，考虑Pod上下文
            global_node_features = self.attention_pooling(node_encodings, pod_encoding)
        else:
            # 使用简单池化
            global_node_features = self.global_pooling(node_encodings)
        
        # 融合Pod特征和节点全局特征
        combined = torch.cat([pod_encoding, global_node_features], dim=1)  # [batch_size, fusion_input_dim]
        
        # 特征融合
        fusion = self.fusion_network(combined)  # [batch_size, hidden_dim//2]
        
        # 计算动作logits
        logits = self.policy_head(fusion)  # [batch_size, action_dim]
        
        # 应用动作掩码
        if action_mask is not None:
            # 将不可行动作的logit设为负无穷（或一个很大的负数）
            masked_logits = logits - (1 - action_mask) * 1e9
        else:
            masked_logits = logits
        
        # 计算概率分布
        probs = F.softmax(masked_logits, dim=-1)
        
        return probs, logits


class CriticNetwork(nn.Module):
    """Critic网络（价值网络）。
    
    评估状态价值。支持选择是否使用注意力机制。
    
    属性:
        node_encoder: 节点特征编码器
        pod_encoder: Pod特征编码器
        attention_pooling: 高效注意力池化层（可选）
        global_pooling: 全局池化层（备用）
        fusion_network: 特征融合网络
        value_head: 价值输出层
        use_attention: 是否使用注意力机制
    """
    
    def __init__(self, 
                node_feat_dim: int = 9, 
                pod_feat_dim: int = 3, 
                hidden_dim: int = 64,
                use_attention: bool = True):  # 新增参数
        """初始化Critic网络。
        
        参数:
            node_feat_dim: 节点特征维度，默认为9
            pod_feat_dim: Pod特征维度，默认为3
            hidden_dim: 隐藏层维度，默认为64
            use_attention: 是否使用注意力机制，默认为True
        """
        super(CriticNetwork, self).__init__()
        
        # 特征编码器 (与Actor共享结构但不共享权重)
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
        
        # 控制是否使用注意力
        self.use_attention = use_attention
        
        if use_attention:
            # 高效注意力池化层
            self.attention_pooling = LinearAttentionPooling(
                hidden_dim=hidden_dim,
                pod_dim=hidden_dim // 2,  # 使用Pod特征维度
                heads=4,
                dropout=0.1
            )
        else:
            # 使用简单的全局池化
            self.global_pooling = GlobalPooling('mean')
        
        # 特征融合网络
        fusion_input_dim = hidden_dim + hidden_dim // 2  # 节点全局特征 + Pod特征
        
        self.fusion_network = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # 价值输出层
        self.value_head = nn.Linear(hidden_dim // 2, 1)
    
    def forward(self, current_pod: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """前向传播。
        
        参数:
            current_pod: 当前Pod特征 [batch_size, pod_feat_dim]
            nodes: 节点特征 [batch_size, num_nodes, node_feat_dim]
            
        返回:
            torch.Tensor: 状态价值 [batch_size, 1]
        """
        # 编码Pod特征
        pod_encoding = self.pod_encoder(current_pod)  # [batch_size, hidden_dim//2]
        
        # 编码节点特征
        node_encodings = self.node_encoder(nodes)  # [batch_size, num_nodes, hidden_dim]
        
        # 聚合节点特征
        if self.use_attention:
            # 使用注意力机制，考虑Pod上下文
            global_node_features = self.attention_pooling(node_encodings, pod_encoding)
        else:
            # 使用简单池化
            global_node_features = self.global_pooling(node_encodings)
        
        # 融合Pod特征和节点全局特征
        combined = torch.cat([pod_encoding, global_node_features], dim=1)  # [batch_size, fusion_input_dim]
        
        # 特征融合
        fusion = self.fusion_network(combined)  # [batch_size, hidden_dim//2]
        
        # 计算状态价值
        value = self.value_head(fusion)  # [batch_size, 1]
        
        return value