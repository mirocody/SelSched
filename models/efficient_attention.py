"""高效注意力机制实现，用于大规模节点环境下的K8s调度强化学习。

Path: simplified_scheduler/models/efficient_attention.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List, Optional, Any, Union


class LinearAttentionPooling(nn.Module):
    """线性复杂度的注意力池化层，针对大规模节点环境优化。
    
    该模块使用线性注意力机制高效处理大量节点，复杂度为O(n)而非标准注意力的O(n²)。
    特别关注当前Pod与各节点的关联性，用于调度决策。
    
    属性:
        hidden_dim: 隐藏层维度
        pod_dim: Pod特征维度
        heads: 注意力头数量
        dropout: Dropout比率
    """
    
    def __init__(self, 
                hidden_dim: int, 
                pod_dim: Optional[int] = None, 
                heads: int = 4, 
                dropout: float = 0.1):
        """初始化线性注意力池化层。
        
        参数:
            hidden_dim: 隐藏层维度
            pod_dim: Pod特征维度，用于条件注意力，默认为None
            heads: 注意力头数量，默认为4
            dropout: Dropout比率，默认为0.1
        """
        super(LinearAttentionPooling, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        assert self.head_dim * heads == hidden_dim, "hidden_dim必须能被heads整除"
        
        # 线性变换层
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        
        # 如果有Pod特征，增加条件注意力
        self.has_pod_context = pod_dim is not None
        if self.has_pod_context:
            # Pod上下文条件注意力
            self.pod_context_layer = nn.Linear(pod_dim, hidden_dim)
            # 修正：调整context_gate以适配head_dim而非hidden_dim
            self.context_gate = nn.Linear(self.head_dim, self.head_dim)
        
        # 输出投影层
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # 节点重要性评分
        self.node_importance = nn.Linear(hidden_dim, 1)
    
    def _kernel_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """特征映射函数，用于线性注意力计算。
        
        使用ReLU+归一化作为简单高效的核函数。
        
        参数:
            x: 输入张量 [batch_size, seq_len, hidden_dim]
            
        返回:
            torch.Tensor: 映射后的特征 [batch_size, seq_len, hidden_dim]
        """
        # 使用简单的ReLU作为核函数，然后L2归一化
        return F.normalize(F.relu(x), p=2, dim=-1)
    
    def forward(self, 
               nodes: torch.Tensor, 
               pod_context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向传播。
        
        参数:
            nodes: 节点特征 [batch_size, num_nodes, hidden_dim]
            pod_context: 可选的Pod上下文特征 [batch_size, pod_dim]
            
        返回:
            torch.Tensor: 聚合后的特征 [batch_size, hidden_dim]
        """
        # 输入形状: [batch_size, num_nodes, hidden_dim]
        batch_size, num_nodes, _ = nodes.shape
        
        if num_nodes == 0:
            # 处理边缘情况：没有节点
            return torch.zeros((batch_size, self.hidden_dim), device=nodes.device)
        
        # 应用线性变换
        q = self.query(nodes)
        k = self.key(nodes)
        v = self.value(nodes)
        
        # 重塑为多头形式
        q = q.view(batch_size, num_nodes, self.heads, self.head_dim)
        k = k.view(batch_size, num_nodes, self.heads, self.head_dim)
        v = v.view(batch_size, num_nodes, self.heads, self.head_dim)
        
        # 应用特征映射函数 - 线性注意力的关键
        q_prime = self._kernel_feature_map(q)
        k_prime = self._kernel_feature_map(k)
        
        # 调整为 [batch_size, heads, num_nodes, head_dim]
        q_prime = q_prime.permute(0, 2, 1, 3)
        k_prime = k_prime.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        
        # 安全处理：确保不出现NaN或inf
        q_prime = torch.nan_to_num(q_prime)
        k_prime = torch.nan_to_num(k_prime)
        
        # 计算 K^T·V -> [batch_size, heads, head_dim, head_dim]
        kv = torch.matmul(k_prime.transpose(-2, -1), v)
        
        # 计算 Q·(K^T·V) -> [batch_size, heads, num_nodes, head_dim]
        attn_output = torch.matmul(q_prime, kv)
        
        # 应用Pod上下文条件，如果有的话
        if self.has_pod_context and pod_context is not None:
            try:
                # 转换Pod上下文
                pod_features = self.pod_context_layer(pod_context).unsqueeze(1)  # [batch_size, 1, hidden_dim]
                pod_features = pod_features.expand(-1, num_nodes, -1)  # [batch_size, num_nodes, hidden_dim]
                pod_features = pod_features.view(batch_size, num_nodes, self.heads, self.head_dim)
                pod_features = pod_features.permute(0, 2, 1, 3)  # [batch_size, heads, num_nodes, head_dim]
                
                # 生成注意力门控 - 使用flat形式避免维度问题
                pod_features_flat = pod_features.reshape(-1, self.head_dim)
                gate_flat = torch.sigmoid(self.context_gate(pod_features_flat))
                gate = gate_flat.view(batch_size, self.heads, num_nodes, self.head_dim)
                
                # 应用门控
                attn_output = attn_output * gate
            except Exception as e:
                print(f"Pod上下文处理错误，跳过: {str(e)}")
        
        # 恢复形状并合并多头
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()  # [batch_size, num_nodes, heads, head_dim]
        attn_output = attn_output.view(batch_size, num_nodes, self.hidden_dim)
        
        # 计算节点重要性用于最终聚合
        node_weights = torch.softmax(self.node_importance(attn_output), dim=1)  # [batch_size, num_nodes, 1]
        
        # 加权聚合
        pooled = torch.sum(attn_output * node_weights, dim=1)  # [batch_size, hidden_dim]
        
        # 输出投影
        pooled = self.output_projection(pooled)
        pooled = self.dropout(pooled)
        
        # 全局池化特征
        global_pooled = torch.mean(nodes, dim=1)  # [batch_size, hidden_dim]
        
        # 残差连接和层标准化
        final_output = self.layer_norm(pooled + global_pooled)
        
        return final_output


class EfficientNodeAttention(nn.Module):
    """高效节点注意力模块，用于大规模K8s调度环境。
    
    通过部分注意力和分组机制处理大量节点，避免标准多头注意力的O(n²)复杂度。
    
    属性:
        node_feat_dim: 节点特征维度
        hidden_dim: 隐藏层维度
        num_groups: 分组数量，通过分组降低复杂度
        dropout: Dropout比率
    """
    
    def __init__(self, 
                node_feat_dim: int, 
                hidden_dim: int, 
                num_groups: int = 4, 
                dropout: float = 0.1):
        """初始化高效节点注意力模块。
        
        参数:
            node_feat_dim: 节点特征维度
            hidden_dim: 隐藏层维度
            num_groups: 分组数量，默认为4
            dropout: Dropout比率，默认为0.1
        """
        super(EfficientNodeAttention, self).__init__()
        
        self.node_feat_dim = node_feat_dim
        self.hidden_dim = hidden_dim
        self.num_groups = num_groups
        self.group_dim = hidden_dim // num_groups
        
        # 特征变换层
        self.input_transform = nn.Linear(node_feat_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # 分组自注意力 - 确保每个组的Linear注意力处理正确的特征维度
        self.group_attentions = nn.ModuleList([
            LinearAttentionPooling(hidden_dim=self.group_dim, dropout=dropout)
            for _ in range(num_groups)
        ])
        
        # 输出层
        self.output_transform = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        """前向传播。
        
        参数:
            nodes: 节点特征 [batch_size, num_nodes, node_feat_dim]
            
        返回:
            torch.Tensor: 节点表示 [batch_size, hidden_dim]
        """
        batch_size, num_nodes, _ = nodes.shape
        
        # 特征变换
        x = self.input_transform(nodes)  # [batch_size, num_nodes, hidden_dim]
        x = F.relu(x)
        x = self.dropout(x)
        
        # 分割为多个组
        group_size = self.hidden_dim // self.num_groups
        node_groups = torch.split(x, group_size, dim=-1)
        
        # 对每个组应用线性注意力，然后合并结果
        group_outputs = []
        for i, group in enumerate(node_groups):
            group_output = self.group_attentions[i](group)
            group_outputs.append(group_output)
        
        # 合并组输出
        combined = torch.cat(group_outputs, dim=-1)  # [batch_size, hidden_dim]
        
        # 输出变换
        output = self.output_transform(combined)
        
        # 全局池化用于残差连接
        global_pooled = torch.mean(x, dim=1)  # [batch_size, hidden_dim]
        
        # 残差连接和层标准化
        output = self.layer_norm(output + global_pooled)
        
        return output