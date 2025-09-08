# config/ablation/no_all.py
from config.ablation.base_loader import load_base_config

CONFIG = load_base_config()
# 去掉线性注意力
ppo_params = CONFIG.setdefault('ppo_params', {})
ppo_params['use_attention'] = False
# 简化特征
ppo_params['node_feat_dim'] = 3


env_params = CONFIG.setdefault('environment_params', {})
# 简化特征
env_params['node_feature_mode'] = 'simple'
# 去掉多轮
env_params['max_rounds'] = 1
env_params['round_penalty'] = 0

env_params['max_ineffective_rounds'] = 3


CONFIG['experiment_name'] = 'ablation_no_all'
CONFIG['description'] = '消融实验：所有新增的特性都去掉'
