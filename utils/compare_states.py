"""Tool for comparing training and testing states.

Path: simplified_scheduler/utils/compare_states.py
"""

import pickle
import numpy as np
import os
import sys
from typing import Dict, Any, List

def load_state(file_path: str) -> Dict[str, Any]:
    """Load state file.
    
    Args:
        file_path: State file path
        
    Returns:
        Dict[str, Any]: State dictionary
    """
    with open(file_path, 'rb') as f:
        return pickle.load(f)

def compare_states(state1: Dict[str, Any], state2: Dict[str, Any]) -> List[str]:
    """Compare two states and find differences.
    
    Args:
        state1: First state
        state2: Second state
        
    Returns:
        List[str]: List of differences
    """
    differences = []
    
    # Check if keys are consistent
    keys1 = set(state1.keys())
    keys2 = set(state2.keys())
    
    if keys1 != keys2:
        differences.append(f"Keys inconsistent: state1={keys1}, state2={keys2}")
    
    # Compare values of common keys
    common_keys = keys1.intersection(keys2)
    for key in common_keys:
        if isinstance(state1[key], np.ndarray) and isinstance(state2[key], np.ndarray):
            if state1[key].shape != state2[key].shape:
                differences.append(f"Key '{key}' has different shape: {state1[key].shape} vs {state2[key].shape}")
            elif not np.array_equal(state1[key], state2[key]):
                differences.append(f"Key '{key}' has different values")
                # If it's small array, print detailed differences
                if state1[key].size < 20:
                    differences.append(f"state1[{key}] = {state1[key]}")
                    differences.append(f"state2[{key}] = {state2[key]}")
        elif isinstance(state1[key], list) and isinstance(state2[key], list):
            if len(state1[key]) != len(state2[key]):
                differences.append(f"Key '{key}' has different length: {len(state1[key])} vs {len(state2[key])}")
            else:
                # Compare list contents
                for i, (item1, item2) in enumerate(zip(state1[key], state2[key])):
                    if isinstance(item1, np.ndarray) and isinstance(item2, np.ndarray):
                        if not np.array_equal(item1, item2):
                            differences.append(f"Key '{key}' has different value at index {i}")
                    elif item1 != item2:
                        differences.append(f"Key '{key}' has different value at index {i}: {item1} vs {item2}")
        elif state1[key] != state2[key]:
            differences.append(f"Key '{key}' has different values: {state1[key]} vs {state2[key]}")
    
    return differences

def main():
    """Main function."""
    # Ensure debug_data directory exists
    if not os.path.exists('debug_data'):
        print("Error: 'debug_data' directory does not exist. Please run training and testing first.")
        sys.exit(1)
    
    # Try to load state files
    train_state_path = 'debug_data/train_initial_state.pkl'
    test_state_path = 'debug_data/test_initial_state.pkl'
    
    if not os.path.exists(train_state_path):
        print(f"Error: Training state file '{train_state_path}' does not exist.")
        sys.exit(1)
    
    if not os.path.exists(test_state_path):
        print(f"Error: Test state file '{test_state_path}' does not exist.")
        sys.exit(1)
    
    print("Loading state files...")
    train_state = load_state(train_state_path)
    test_state = load_state(test_state_path)
    
    print("Comparing states...")
    differences = compare_states(train_state, test_state)
    
    if differences:
        print(f"Found {len(differences)} differences:")
        for i, diff in enumerate(differences, 1):
            print(f"{i}. {diff}")
    else:
        print("Training and test states are completely consistent!")

if __name__ == "__main__":
    main()