"""Main run script for training, evaluating K8s reinforcement learning scheduler and viewing replays.

Path: simplified_scheduler/run.py
"""

import os
import argparse
import json
import numpy as np
import torch
import random
import sys
import glob
from datetime import datetime
from typing import Dict, Any, Optional, List

from config import DEFAULT_CONFIG
from training import Trainer, Evaluator



def set_random_seed(seed: int):
    """Set random seed.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def parse_args():
    """Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(description='K8s Reinforcement Learning Scheduler')
    
    parser.add_argument('--mode', type=str, default='train', 
                        choices=['train', 'test', 'compare', 'replay'],
                        help='Run mode: train(training), test(testing), compare(comparison), replay(view replay)')
    parser.add_argument('--config', type=str, default=None,
                        help='Config file path, default None (use default config)')
    parser.add_argument('--model', type=str, default=None,
                        help='Model path, required for test mode, default None')
    parser.add_argument('--episodes', type=int, default=None,
                        help='Training/testing episodes, default uses config file setting')
    parser.add_argument('--output-dir', type=str, default='output',
                        help='Output directory, default is output')
    parser.add_argument('--no-timestamp', action='store_true',
                        help='Do not add timestamp subdirectory to output directory (must be used with --output-dir)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed, default is 42')
    parser.add_argument('--device', type=str, default='auto',
                        help='Computing device, options: cpu, cuda, mps, auto, default is auto')
    parser.add_argument('--render', action='store_true',
                        help='Whether to render environment')
    parser.add_argument('--debug', action='store_true',
                        help='Whether to enable detailed debug mode')
    parser.add_argument('--strategies', type=str, default=None,
                        help='List of strategies to evaluate, comma-separated, only valid in compare mode')
    parser.add_argument('--baseline', action='store_true',
                        help='Only evaluate all baseline strategies, do not load RL model (only valid in compare mode)')
    
    return parser.parse_args()


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration.
    
    Args:
        config_path: Config file path, default None
        
    Returns:
        Dict[str, Any]: Configuration dictionary
    """
    # Use default configuration
    from config import DEFAULT_CONFIG
    config = DEFAULT_CONFIG.copy()
    
    # Load custom configuration
    if config_path is not None:
        if config_path.endswith('.py'):
            # Load Python configuration
            import importlib.util
            spec = importlib.util.spec_from_file_location("custom_config", config_path)
            custom_config_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(custom_config_module)
            custom_config = getattr(custom_config_module, 'CONFIG', {})
        elif config_path.endswith('.json'):
            # Load JSON configuration
            with open(config_path, 'r') as f:
                custom_config = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path}")
        
        # Recursively update configuration
        update_dict(config, custom_config)
    
    return config


def update_dict(d: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update dictionary.
    
    Args:
        d: Target dictionary
        u: Update dictionary
        
    Returns:
        Dict[str, Any]: Updated dictionary
    """
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            update_dict(d[k], v)
        else:
            d[k] = v
    return d


def get_device(device_arg: str) -> torch.device:
    """Get computing device.
    
    Args:
        device_arg: Device parameter
        
    Returns:
        torch.device: Computing device
    """
    if device_arg == 'auto':
        # First check if CUDA is available
        if torch.cuda.is_available():
            return torch.device('cuda')
        # Then check if MPS is available (for Apple Silicon)
        elif hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        # Finally default to CPU
        else:
            return torch.device('cpu')
    return torch.device(device_arg)


def create_output_dir(output_dir: str, mode: str, use_timestamp: bool = True) -> str:
    """Create output directory.
    
    Args:
        output_dir: Output directory base path
        mode: Run mode
        use_timestamp: Whether to add timestamp
        
    Returns:
        str: Output directory path
    """
    if use_timestamp:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        full_path = os.path.join(output_dir, f'run_{mode}_{timestamp}')
    else:
        full_path = output_dir
    
    os.makedirs(full_path, exist_ok=True)
    return full_path


def save_config(config: Dict[str, Any], output_dir: str):
    """Save configuration.
    
    Args:
        config: Configuration dictionary
        output_dir: Output directory path
    """
    config_path = os.path.join(output_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)


def list_replay_files(replay_dir: str) -> List[str]:
    """List all replay files in directory.
    
    Args:
        replay_dir: Replay files directory
        
    Returns:
        List[str]: List of replay file paths
    """
    pattern = os.path.join(replay_dir, "replay_*.json")
    files = glob.glob(pattern)
    return sorted(files)


def select_replay_file(replay_files: List[str]) -> Optional[str]:
    """Interactively select replay file.
    
    Args:
        replay_files: Replay files list
        
    Returns:
        Optional[str]: Selected file path, return None if cancelled
    """
    print("\nAvailable replay files:")
    for i, file_path in enumerate(replay_files):
        filename = os.path.basename(file_path)
        # Try to read file metadata
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                metadata = data.get('metadata', {})
                strategy = metadata.get('strategy', 'Unknown')
                episode_id = metadata.get('episode_id', 'Unknown')
                timestamp = metadata.get('timestamp', 'Unknown')
                
                print(f"{i+1}. {filename}")
                print(f"   Strategy: {strategy}, Episode ID: {episode_id}")
                print(f"   Time: {timestamp}")
        except:
            print(f"{i+1}. {filename}")
    
    while True:
        try:
            user_input = input("\nPlease select the replay file to view (enter number, or 'q' to quit): ")
            
            if user_input.lower() == 'q':
                return None
            
            if user_input.isdigit():
                index = int(user_input) - 1
                if 0 <= index < len(replay_files):
                    return replay_files[index]
            
            print("Invalid selection, please re-enter.")
            
        except KeyboardInterrupt:
            return None
        except Exception as e:
            print(f"Input error: {str(e)}")
            return None


def run_replay_mode(args):
    """Run replay mode.
    
    Args:
        args: Command line arguments
    """
    # If it's web mode, no need to specify file
    if args.replay_format == 'web':
        # Find possible replay directories
        possible_dirs = [
            os.path.join(args.output_dir, 'replays'),
            args.output_dir,
            os.path.join(args.output_dir, '*/replays'),
            os.path.join(args.output_dir, '*')
        ]
        
        replay_dir = None
        
        for dir_pattern in possible_dirs:
            if '*' in dir_pattern:
                # Use glob to find matching directories
                matched_dirs = glob.glob(dir_pattern)
                for matched_dir in matched_dirs:
                    if os.path.isdir(matched_dir):
                        if 'replays' in matched_dir:
                            replay_dir = matched_dir
                            break
                        elif list_replay_files(matched_dir):
                            replay_dir = matched_dir
                            break
            else:
                # Directly check directory
                if os.path.isdir(dir_pattern):
                    if list_replay_files(dir_pattern):
                        replay_dir = dir_pattern
                        break
            
            if replay_dir:
                break
        
        if not replay_dir:
            # Use default directory
            replay_dir = os.path.join(args.output_dir, 'replays')
            os.makedirs(replay_dir, exist_ok=True)
        
        # Start Web server
        try:
            from visualization.web_visualizer import WebVisualizer
            visualizer = WebVisualizer(replay_dir, args.port)
            visualizer.start_server()
        except ImportError:
            print("Error: Web visualization module not available.")
            print("Please check if the visualization module is installed.")
            sys.exit(1)
        
        print(f"Web visualization server started, please visit: http://localhost:{args.port}/")
        print("You can select the replay file to view on the page.")
        print("Press Ctrl+C to terminate server...")
        
        # Keep server running
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down server...")
        finally:
            visualizer.stop_server()
    
    else:  # terminal mode
        # If file is directly specified
        if args.replay_file:
            if not os.path.exists(args.replay_file):
                print(f"Error: File does not exist: {args.replay_file}")
                sys.exit(1)
            
            replay_file = args.replay_file
        else:
            # Find replay files
            replay_dir = args.output_dir
            
            # Check different possible directory structures
            possible_dirs = [
                os.path.join(replay_dir, 'replays'),
                replay_dir,
                os.path.join(replay_dir, '*/replays'),
                os.path.join(replay_dir, '*')
            ]
            
            replay_files = []
            
            for dir_pattern in possible_dirs:
                if '*' in dir_pattern:
                    # Use glob to find matching directories
                    matched_dirs = glob.glob(dir_pattern)
                    for matched_dir in matched_dirs:
                        if os.path.isdir(matched_dir):
                            files = list_replay_files(matched_dir)
                            replay_files.extend(files)
                else:
                    # Directly check directory
                    if os.path.isdir(dir_pattern):
                        files = list_replay_files(dir_pattern)
                        replay_files.extend(files)
            
            # Remove duplicates
            replay_files = list(set(replay_files))
            
            if not replay_files:
                print(f"No replay files found in {replay_dir} and its subdirectories.")
                sys.exit(1)
            
            # Select replay file
            replay_file = select_replay_file(replay_files)
            
            if replay_file is None:
                print("Cancel viewing replay.")
                sys.exit(0)
        
        print(f"\nViewing replay file: {replay_file}")
        
        try:
            from visualization.replay_visualizer import TerminalVisualizer
            visualizer = TerminalVisualizer(replay_file)
            visualizer.start()
        except KeyboardInterrupt:
            print("\nUser interrupted, exiting.")
        except ImportError:
            print("Error: Terminal visualization module not available.")
            print("Please check if the visualization module is installed.")
            sys.exit(1)
        except Exception as e:
            print(f"Visualization error: {str(e)}")
            sys.exit(1)


def debug_model(config: Dict[str, Any], model_path: str, output_dir: str, device: torch.device, num_episodes: int = 1):
    """Debug RL model decision process in detail.
    
    Args:
        config: Configuration dictionary
        model_path: Model path
        output_dir: Output directory
        device: Computing device
        num_episodes: Number of debug episodes, default 1
    
    Returns:
        Dict[str, Any]: Evaluation metrics summary
    """
    # Create evaluator
    evaluator = Evaluator(config, output_dir, model_path, device)
    
    # Create debug log file
    debug_log_path = os.path.join(output_dir, "debug_decision_process.log")
    with open(debug_log_path, "w") as f:
        # Redirect standard output to file
        original_stdout = sys.stdout
        sys.stdout = f
        
        print(f"=== Debugging RL model: {model_path} ===")
        print(f"Device: {device}")
        print("\n=== Environment Configuration ===")
        print(f"Number of nodes: {len(evaluator.env.cluster.nodes)}")
        print(f"Node configuration:")
        for i, node in enumerate(evaluator.env.cluster.nodes):
            print(f"  Node-{i}: CPU={node.cpu_capacity}, Memory={node.memory_capacity}, GPU={node.gpu_capacity}")
        
        print(f"\nNumber of Pods: {len(evaluator.env.cluster.pods)}")
        print(f"Pod configuration:")
        for i, pod in enumerate(evaluator.env.cluster.pods):
            print(f"  Pod-{i}: CPU={pod.cpu_request}, Memory={pod.memory_request}, GPU={pod.gpu_request}")
        
        print("\n=== Starting detailed evaluation ===")
        detailed_results = []
        
        for episode in range(num_episodes):
            print(f"\n[Episode {episode+1}/{num_episodes}]")
            # Evaluate single episode in render mode, recording decision process in detail
            episode_metrics = evaluator._evaluate_episode(render=True)
            detailed_results.append(episode_metrics)
            
            print(f"\nEpisode results:")
            print(f"  Reward: {episode_metrics['reward']:.2f}")
            print(f"  GPU allocation rate: {episode_metrics['gpu_allocation_rate']:.2f}")
            print(f"  Pod success rate: {episode_metrics['pod_success_rate']:.2f}")
        
        # Calculate average metrics
        avg_reward = sum(r['reward'] for r in detailed_results) / len(detailed_results)
        avg_gpu_rate = sum(r['gpu_allocation_rate'] for r in detailed_results) / len(detailed_results)
        avg_pod_rate = sum(r['pod_success_rate'] for r in detailed_results) / len(detailed_results)
        
        print("\n=== Overall evaluation results ===")
        print(f"Average reward: {avg_reward:.2f}")
        print(f"Average GPU allocation rate: {avg_gpu_rate:.2f}")
        print(f"Average Pod success rate: {avg_pod_rate:.2f}")
        
        # Restore standard output
        sys.stdout = original_stdout
    
    print(f"Detailed debug log saved to: {debug_log_path}")
    
    # Return evaluation summary
    return {
        'reward': avg_reward,
        'gpu_allocation_rate': avg_gpu_rate,
        'pod_success_rate': avg_pod_rate
    }


def main():
    """Main function."""
    # Parse command line arguments
    args = parse_args()
    
    # Validate parameter combinations
    if args.no_timestamp:
        if args.output_dir == 'output':  # Default value
            print("Error: Must explicitly specify --output-dir parameter when using --no-timestamp parameter")
            print("Example: python run.py --mode train --output-dir my_results --no-timestamp")
            sys.exit(1)
    
    # If it's replay mode, directly run replay function
    if args.mode == 'replay':
        run_replay_mode(args)
        return
    
    # Other modes need to load configuration
    
    # Set random seed
    set_random_seed(args.seed)
    
    # Load configuration
    config = load_config(args.config)
    
    # ===== Key modification: ensure seed is passed to configuration =====
    config['seed'] = args.seed
    print(f"[run.py] Adding seed {args.seed} to configuration")
    
    # Get computing device
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = create_output_dir(args.output_dir, args.mode, use_timestamp=not args.no_timestamp)
    print(f"Output directory: {output_dir}")
    
    # Save configuration
    save_config(config, output_dir)
    
    # Run according to mode
    if args.mode == 'train':
        # Create trainer
        trainer = Trainer(config, output_dir, device, args.episodes)
        
        # Start training
        training_results = trainer.train()
        
        print(f"\nTraining completed.")
        print(f"Best reward: {training_results['best_reward']:.2f}")
        print(f"Final reward: {training_results['final_reward']:.2f}")
        print(f"Final GPU allocation rate: {training_results['final_gpu_rate']:.2f}")
        print(f"Final Pod success rate: {training_results['final_pod_rate']:.2f}")
        
    elif args.mode == 'test':
        if not args.model:
            raise ValueError("Model path is required for test mode")
        
        if args.debug:
            # Use detailed debug mode
            print("\nStarting detailed debug mode...")
            eval_results = debug_model(
                config=config,
                model_path=args.model,
                output_dir=output_dir,
                device=device,
                num_episodes=args.episodes or 1
            )
        else:
            # Create evaluator
            evaluator = Evaluator(config, output_dir, args.model, device)
            
            # Start evaluation
            eval_results = evaluator.evaluate(
                episodes=args.episodes or 10,
                render=args.render,
                detailed=True,  # Set to True to get more analysis data
                enable_replay=args.replay,  # Enable replay functionality
                replay_format=args.replay_format  # Set replay format
            )
        
        print(f"\nTest results:")
        print(f"Average reward: {eval_results['reward']:.2f}")
        print(f"Average GPU allocation rate: {eval_results['gpu_allocation_rate']:.2f}")
        print(f"Average Pod success rate: {eval_results['pod_success_rate']:.2f}")
        
    elif args.mode == 'compare':
        if args.baseline:
            # Baseline mode: no model needed, directly evaluate all baseline strategies
            evaluator = Evaluator(config, output_dir, baseline_only=True, device=device)
            
            # Start comparison (evaluate baseline strategies only)
            compare_results = evaluator.compare_baselines_only(
                episodes=args.episodes or 5,
                detailed=True,
                enable_replay=args.replay,
                replay_format=args.replay_format,
                strategies=args.strategies.split(',') if args.strategies else None
            )
        else:
            # Normal mode: model required
            if not args.model:
                raise ValueError("Model path is required for compare mode (or use --baseline)")
            
            # Create evaluator
            evaluator = Evaluator(config, output_dir, args.model, device)
            
            # Parse strategy list
            strategies = None
            if args.strategies:
                # Remove empty strings, strip leading/trailing spaces
                strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
                
                # If empty list after splitting, set to None to use all strategies
                if not strategies:
                    strategies = None
                else:
                    print(f"Will evaluate the following strategies: {', '.join(strategies)}")

            # Start comparison
            compare_results = evaluator.compare_with_baselines(
                episodes=args.episodes or 5,
                detailed=True,  # Set to True to get more analysis data
                enable_replay=args.replay,  # Enable replay functionality
                replay_format=args.replay_format,  # Set replay format
                strategies=strategies  # Specify strategies to evaluate
            )
        
        print("\nComparison results:")
        for method, metrics in compare_results.items():
            print(f"{method:10} - "
                  f"Reward: {metrics['reward']:.2f}, "
                  f"GPU Rate: {metrics['gpu_allocation_rate']:.2f}, "
                  f"Pod Rate: {metrics['pod_success_rate']:.2f}")
    
    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()