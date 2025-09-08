"""PPO算法实现，支持动作掩码，用于K8s调度强化学习。
修复了处理大规模训练数据时的维度不匹配问题。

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
    """PPO经验回放缓冲区，存储训练所需数据。
    
    属性:
        states: 状态列表
        actions: 动作列表
        action_masks: 动作掩码列表
        probs: 动作概率列表
        rewards: 奖励列表
        dones: 终止标志列表
        values: 状态价值估计列表
        batch_size: 训练批次大小
    """
    
    def __init__(self, batch_size: int = 32):
        """初始化PPO经验回放缓冲区。
        
        参数:
            batch_size: 训练批次大小，默认为32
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
        """存储经验数据。
        
        参数:
            state: 状态字典，包含'current_pod'和'nodes'
            action: 动作(节点索引)
            action_mask: 动作掩码
            prob: 动作概率
            reward: 奖励
            done: 是否终止
            value: 状态价值估计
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
        """清空缓冲区。"""
        self.states = {'current_pod': [], 'nodes': []}
        self.actions = []
        self.action_masks = []
        self.probs = []
        self.rewards = []
        self.dones = []
        self.values = []
    
    def generate_batches(self, device: torch.device) -> List[Dict[str, Union[torch.Tensor, np.ndarray]]]:
        """生成训练批次。
        
        参数:
            device: 计算设备
            
        返回:
            List[Dict[str, torch.Tensor]]: 训练批次列表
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
                'indices': batch_indices  # 添加索引信息以便正确获取优势值和回报
            }
            batches_dict.append(batch_dict)
            
        return batches_dict


class PPOAgent:
    """PPO强化学习代理，支持动作掩码，用于K8s调度。
    
    属性:
        actor: Actor网络
        critic: Critic网络
        actor_optimizer: Actor优化器
        critic_optimizer: Critic优化器
        memory: 经验回放缓冲区
        gamma: 折扣因子
        gae_lambda: GAE平滑参数
        policy_clip: PPO裁剪参数
        value_coef: 价值损失系数
        entropy_coef: 熵损失系数
        update_epochs: 每批数据的PPO更新次数
        device: 计算设备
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
        """初始化PPO代理。
        
        参数:
            action_dim: 动作空间维度
            node_feat_dim: 节点特征维度，默认为9
            pod_feat_dim: Pod特征维度，默认为3
            hidden_dim: 隐藏层维度，默认为64
            lr_actor: Actor学习率，默认为0.0003
            lr_critic: Critic学习率，默认为0.0003
            gamma: 折扣因子，默认为0.99
            gae_lambda: GAE平滑参数，默认为0.95
            policy_clip: PPO裁剪参数，默认为0.2
            value_coef: 价值损失系数，默认为0.5
            entropy_coef: 熵损失系数，默认为0.01
            update_epochs: 每批数据的PPO更新次数，默认为4
            batch_size: 训练批次大小，默认为32
            device: 计算设备，默认为'cpu'
        """
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.policy_clip = policy_clip
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.update_epochs = update_epochs
        
        # 设置设备
        self.device = torch.device(device) if isinstance(device, str) else device
        
        # 初始化网络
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
        
        # 初始化优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # 初始化内存
        self.memory = PPOMemory(batch_size)
        
        # 训练指标
        self.training_stats = {
            'actor_losses': [],
            'critic_losses': [],
            'entropy': [],
            'total_losses': []
        }
    
    def select_action(self, 
                    state: Dict[str, np.ndarray], 
                    evaluate: bool = False) -> Tuple[int, float, float]:
        """选择动作。
        
        参数:
            state: 状态字典，包含'current_pod'、'nodes'和'action_mask'
            evaluate: 是否处于评估模式，默认为False
            
        返回:
            Tuple[int, float, float]: (选择的动作, 动作概率, 状态价值)
        """
        # 准备输入
        current_pod = torch.FloatTensor(state['current_pod']).unsqueeze(0).to(self.device)
        nodes = torch.FloatTensor(state['nodes']).unsqueeze(0).to(self.device)
        action_mask = torch.FloatTensor(state['action_mask']).unsqueeze(0).to(self.device)
        
        # 前向传播
        with torch.no_grad():
            # 获取动作概率分布
            probs, _ = self.actor(current_pod, nodes, action_mask)
            # 获取状态价值
            value = self.critic(current_pod, nodes)
            
            # 处理probs中的NaN值或极小值，使softmax更稳定
            probs = torch.nan_to_num(probs, nan=1e-6, posinf=1.0, neginf=0.0)
            
            # 选择动作
            if evaluate:
                # 确定性策略（选择最高概率的动作）
                # 但仅考虑有效动作
                masked_probs = probs.clone()
                masked_probs[action_mask == 0] = -float('inf')  # 设置无效动作概率为负无穷
                action = torch.argmax(masked_probs, dim=1).item()
            else:
                # 随机采样有效动作
                # 创建分布前先确保无效动作的概率为0
                masked_probs = probs * action_mask
                # 检查是否有可用动作
                valid_actions = action_mask.sum()
                if valid_actions == 0:
                    # 如果没有可用动作，选择第一个动作（会被环境拒绝）
                    action = 0
                else:
                    # 重新归一化概率
                    masked_probs = masked_probs / (masked_probs.sum(dim=1, keepdim=True) + 1e-10)
                    # 确保没有NaN
                    masked_probs = torch.nan_to_num(masked_probs, nan=0.0)
                    # 如果归一化后仍然无效，使用均匀分布
                    if masked_probs.sum() == 0:
                        masked_probs = action_mask / action_mask.sum()
                    dist = torch.distributions.Categorical(masked_probs)
                    action = dist.sample().item()
            
            # 获取动作概率
            action_prob = probs[0, action].item()
        
        return action, action_prob, value.item()
    
    def calculate_advantages_and_returns(self, 
                                        rewards: List[float], 
                                        values: List[float], 
                                        dones: List[bool],
                                        next_value: float) -> Tuple[List[float], List[float]]:
        """计算优势函数和回报。
        
        使用广义优势估计(GAE)计算优势函数。
        
        参数:
            rewards: 奖励列表
            values: 价值估计列表
            dones: 终止标志列表
            next_value: 最后状态的价值估计
            
        返回:
            Tuple[List[float], List[float]]: (优势函数, 回报)
        """
        advantages = []
        returns = []
        gae = 0
        
        # 从后向前计算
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
        """更新策略和价值网络。
        
        返回:
            Dict[str, float]: 训练统计信息
        """
        # 如果没有足够的数据进行更新
        if len(self.memory.actions) == 0:
            return {
                'actor_loss': 0,
                'critic_loss': 0,
                'entropy': 0,
                'total_loss': 0
            }
        
        # 计算优势函数和回报
        # 假设终止状态的下一个状态价值为0
        next_value = 0
        advantages, returns = self.calculate_advantages_and_returns(
            self.memory.rewards,
            self.memory.values,
            self.memory.dones,
            next_value
        )
        
        # 将优势和回报转换为numpy数组，方便后续处理
        advantages_np = np.array(advantages)
        returns_np = np.array(returns)
        
        # 生成训练批次
        batches = self.memory.generate_batches(self.device)
        
        # 训练统计
        actor_losses = []
        critic_losses = []
        entropies = []
        total_losses = []
        
        # 多轮更新
        for _ in range(self.update_epochs):
            for batch in batches:
                # 准备数据
                current_pod = batch['current_pod']
                nodes = batch['nodes']
                actions = batch['actions']
                action_masks = batch['action_masks']
                old_probs = batch['old_probs']
                
                # 使用batch的索引获取对应的优势和回报
                batch_indices = batch.get('indices', [])
                
                # 确保我们有正确的索引
                if len(batch_indices) > 0:
                    advantages_batch = torch.FloatTensor(advantages_np[batch_indices]).to(self.device)
                    returns_batch = torch.FloatTensor(returns_np[batch_indices]).to(self.device)
                else:
                    # 如果没有索引信息（这不应该发生），使用整个数据集
                    advantages_batch = torch.FloatTensor(advantages_np).to(self.device)
                    returns_batch = torch.FloatTensor(returns_np).to(self.device)
                
                # 重新计算动作概率
                probs, _ = self.actor(current_pod, nodes, action_masks)
                
                # 提取选择的动作的概率
                dist = torch.distributions.Categorical(probs)
                new_probs = dist.log_prob(actions).exp()
                
                # 计算概率比率
                prob_ratio = new_probs / (old_probs + 1e-10)
                
                # 计算PPO裁剪目标
                weighted_advantages = advantages_batch
                surrogate1 = prob_ratio * weighted_advantages
                surrogate2 = torch.clamp(prob_ratio, 1.0 - self.policy_clip, 1.0 + self.policy_clip) * weighted_advantages
                actor_loss = -torch.min(surrogate1, surrogate2).mean()
                
                # 计算价值损失
                values = self.critic(current_pod, nodes).squeeze()
                critic_loss = F.mse_loss(values, returns_batch)
                
                # 计算熵损失
                entropy_loss = -dist.entropy().mean()
                
                # 计算总损失
                total_loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * entropy_loss
                
                # 反向传播
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_loss.backward()
                
                # 更新网络参数
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                
                # 记录损失
                actor_losses.append(actor_loss.item())
                critic_losses.append(critic_loss.item())
                entropies.append(-entropy_loss.item())  # 取负，使其为正
                total_losses.append(total_loss.item())
        
        # 更新后清空内存
        self.memory.clear()
        
        # 计算平均损失
        avg_actor_loss = np.mean(actor_losses)
        avg_critic_loss = np.mean(critic_losses)
        avg_entropy = np.mean(entropies)
        avg_total_loss = np.mean(total_losses)
        
        # 记录训练统计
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
        """保存模型。
        
        参数:
            path: 保存路径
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
        """加载模型。
        
        参数:
            path: 模型路径
        """
        try:
            # 首先尝试兼容性较高的加载方式
            import pickle
            checkpoint = torch.load(path, map_location=self.device, weights_only=False, pickle_module=pickle)
        except:
            # 如果失败，使用不带weights_only参数的方式加载
            checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        
        if 'training_stats' in checkpoint:
            self.training_stats = checkpoint['training_stats']