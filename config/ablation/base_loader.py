# config/ablation/base_loader.py
import os
import sys
import copy

def load_base_config(node_scale=None):
    """
    Load base configuration, read default demo_config configuration from config directory
    
    Args:
        node_scale: Node scale parameter (kept for interface compatibility, but no longer used)
    
    Returns:
        Base configuration dictionary
    """
    # Import default configuration
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from demo_config import CONFIG
    
    # Return deep copy of default configuration
    return copy.deepcopy(CONFIG)