# config/ablation/no_attention.py
from config.ablation.base_loader import load_base_config

# 加载基础配置（支持多节点规模）
CONFIG = load_base_config()
ppo_cfg = CONFIG.setdefault('ppo_params', {})
ppo_cfg['use_attention'] = False