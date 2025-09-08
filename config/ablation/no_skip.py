# config/ablation/no_skip.py
from config.ablation.base_loader import load_base_config

# 加载基础配置（支持多节点规模）
CONFIG = load_base_config()

# 禁用延迟调度机制（skip action）
CONFIG['enable_skip_action'] = False