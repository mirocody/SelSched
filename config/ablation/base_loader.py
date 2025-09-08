# config/ablation/base_loader.py
import os
import sys
import copy

def load_base_config(node_scale=None):
    """
    加载基础配置，从config目录下读取默认的demo_config配置
    
    Args:
        node_scale: 节点规模参数（保留接口兼容性，但不再使用）
    
    Returns:
        基础配置字典
    """
    # 导入默认配置
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from demo_config import CONFIG
    
    # 返回默认配置的深拷贝
    return copy.deepcopy(CONFIG)