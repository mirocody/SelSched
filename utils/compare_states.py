"""比较训练和测试状态的工具。

Path: simplified_scheduler/utils/compare_states.py
"""

import pickle
import numpy as np
import os
import sys
from typing import Dict, Any, List

def load_state(file_path: str) -> Dict[str, Any]:
    """加载状态文件。
    
    参数:
        file_path: 状态文件路径
        
    返回:
        Dict[str, Any]: 状态字典
    """
    with open(file_path, 'rb') as f:
        return pickle.load(f)

def compare_states(state1: Dict[str, Any], state2: Dict[str, Any]) -> List[str]:
    """比较两个状态，找出差异。
    
    参数:
        state1: 第一个状态
        state2: 第二个状态
        
    返回:
        List[str]: 差异列表
    """
    differences = []
    
    # 检查键是否一致
    keys1 = set(state1.keys())
    keys2 = set(state2.keys())
    
    if keys1 != keys2:
        differences.append(f"Keys不一致: state1={keys1}, state2={keys2}")
    
    # 比较共同键的值
    common_keys = keys1.intersection(keys2)
    for key in common_keys:
        if isinstance(state1[key], np.ndarray) and isinstance(state2[key], np.ndarray):
            if state1[key].shape != state2[key].shape:
                differences.append(f"键'{key}'的形状不同: {state1[key].shape} vs {state2[key].shape}")
            elif not np.array_equal(state1[key], state2[key]):
                differences.append(f"键'{key}'的值不同")
                # 如果是小数组，打印详细差异
                if state1[key].size < 20:
                    differences.append(f"state1[{key}] = {state1[key]}")
                    differences.append(f"state2[{key}] = {state2[key]}")
        elif isinstance(state1[key], list) and isinstance(state2[key], list):
            if len(state1[key]) != len(state2[key]):
                differences.append(f"键'{key}'的长度不同: {len(state1[key])} vs {len(state2[key])}")
            else:
                # 比较列表内容
                for i, (item1, item2) in enumerate(zip(state1[key], state2[key])):
                    if isinstance(item1, np.ndarray) and isinstance(item2, np.ndarray):
                        if not np.array_equal(item1, item2):
                            differences.append(f"键'{key}'的索引{i}处的值不同")
                    elif item1 != item2:
                        differences.append(f"键'{key}'的索引{i}处的值不同: {item1} vs {item2}")
        elif state1[key] != state2[key]:
            differences.append(f"键'{key}'的值不同: {state1[key]} vs {state2[key]}")
    
    return differences

def main():
    """主函数。"""
    # 确保debug_data目录存在
    if not os.path.exists('debug_data'):
        print("错误: 'debug_data'目录不存在。请先运行训练和测试.")
        sys.exit(1)
    
    # 尝试加载状态文件
    train_state_path = 'debug_data/train_initial_state.pkl'
    test_state_path = 'debug_data/test_initial_state.pkl'
    
    if not os.path.exists(train_state_path):
        print(f"错误: 训练状态文件'{train_state_path}'不存在。")
        sys.exit(1)
    
    if not os.path.exists(test_state_path):
        print(f"错误: 测试状态文件'{test_state_path}'不存在。")
        sys.exit(1)
    
    print("加载状态文件...")
    train_state = load_state(train_state_path)
    test_state = load_state(test_state_path)
    
    print("比较状态...")
    differences = compare_states(train_state, test_state)
    
    if differences:
        print(f"发现{len(differences)}个差异:")
        for i, diff in enumerate(differences, 1):
            print(f"{i}. {diff}")
    else:
        print("训练和测试状态完全一致!")

if __name__ == "__main__":
    main()