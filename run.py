"""主运行脚本，用于训练、评估K8s强化学习调度器以及查看回放。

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
    """设置随机种子。
    
    参数:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def parse_args():
    """解析命令行参数。
    
    返回:
        argparse.Namespace: 解析后的参数
    """
    parser = argparse.ArgumentParser(description='K8s强化学习调度器')
    
    parser.add_argument('--mode', type=str, default='train', 
                        choices=['train', 'test', 'compare', 'replay'],
                        help='运行模式: train(训练), test(测试), compare(比较), replay(查看回放)')
    parser.add_argument('--config', type=str, default=None,
                        help='配置文件路径，默认为None(使用默认配置)')
    parser.add_argument('--model', type=str, default=None,
                        help='模型路径，测试模式时必需，默认为None')
    parser.add_argument('--episodes', type=int, default=None,
                        help='训练/测试回合数，默认使用配置文件设置')
    parser.add_argument('--output-dir', type=str, default='output',
                        help='输出目录，默认为output')
    parser.add_argument('--no-timestamp', action='store_true',
                        help='不在输出目录中添加时间戳子目录（必须与--output-dir一起使用）')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子，默认为42')
    parser.add_argument('--device', type=str, default='auto',
                        help='计算设备，可选项: cpu, cuda, mps, auto，默认为auto')
    parser.add_argument('--render', action='store_true',
                        help='是否渲染环境')
    parser.add_argument('--debug', action='store_true',
                        help='是否启用详细调试模式')
    parser.add_argument('--strategies', type=str, default=None,
                        help='要评估的策略列表，以逗号分隔，仅在compare模式有效')
    parser.add_argument('--baseline', action='store_true',
                        help='仅评估所有baseline策略，不加载RL模型（仅在compare模式有效）')
    
    return parser.parse_args()


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """加载配置。
    
    参数:
        config_path: 配置文件路径，默认为None
        
    返回:
        Dict[str, Any]: 配置字典
    """
    # 使用默认配置
    from config import DEFAULT_CONFIG
    config = DEFAULT_CONFIG.copy()
    
    # 加载自定义配置
    if config_path is not None:
        if config_path.endswith('.py'):
            # 加载Python配置
            import importlib.util
            spec = importlib.util.spec_from_file_location("custom_config", config_path)
            custom_config_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(custom_config_module)
            custom_config = getattr(custom_config_module, 'CONFIG', {})
        elif config_path.endswith('.json'):
            # 加载JSON配置
            with open(config_path, 'r') as f:
                custom_config = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path}")
        
        # 递归更新配置
        update_dict(config, custom_config)
    
    return config


def update_dict(d: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """递归更新字典。
    
    参数:
        d: 目标字典
        u: 更新字典
        
    返回:
        Dict[str, Any]: 更新后的字典
    """
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            update_dict(d[k], v)
        else:
            d[k] = v
    return d


def get_device(device_arg: str) -> torch.device:
    """获取计算设备。
    
    参数:
        device_arg: 设备参数
        
    返回:
        torch.device: 计算设备
    """
    if device_arg == 'auto':
        # 首先检查CUDA是否可用
        if torch.cuda.is_available():
            return torch.device('cuda')
        # 然后检查MPS是否可用(适用于Apple Silicon)
        elif hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        # 最后默认使用CPU
        else:
            return torch.device('cpu')
    return torch.device(device_arg)


def create_output_dir(output_dir: str, mode: str, use_timestamp: bool = True) -> str:
    """创建输出目录。
    
    参数:
        output_dir: 输出目录基路径
        mode: 运行模式
        use_timestamp: 是否添加时间戳
        
    返回:
        str: 输出目录路径
    """
    if use_timestamp:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        full_path = os.path.join(output_dir, f'run_{mode}_{timestamp}')
    else:
        full_path = output_dir
    
    os.makedirs(full_path, exist_ok=True)
    return full_path


def save_config(config: Dict[str, Any], output_dir: str):
    """保存配置。
    
    参数:
        config: 配置字典
        output_dir: 输出目录路径
    """
    config_path = os.path.join(output_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)


def list_replay_files(replay_dir: str) -> List[str]:
    """列出目录中的所有回放文件。
    
    参数:
        replay_dir: 回放文件目录
        
    返回:
        List[str]: 回放文件路径列表
    """
    pattern = os.path.join(replay_dir, "replay_*.json")
    files = glob.glob(pattern)
    return sorted(files)


def select_replay_file(replay_files: List[str]) -> Optional[str]:
    """交互式选择回放文件。
    
    参数:
        replay_files: 回放文件列表
        
    返回:
        Optional[str]: 选择的文件路径，如果取消则返回None
    """
    print("\n可用的回放文件:")
    for i, file_path in enumerate(replay_files):
        filename = os.path.basename(file_path)
        # 尝试读取文件元数据
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                metadata = data.get('metadata', {})
                strategy = metadata.get('strategy', 'Unknown')
                episode_id = metadata.get('episode_id', 'Unknown')
                timestamp = metadata.get('timestamp', 'Unknown')
                
                print(f"{i+1}. {filename}")
                print(f"   策略: {strategy}, 回合ID: {episode_id}")
                print(f"   时间: {timestamp}")
        except:
            print(f"{i+1}. {filename}")
    
    while True:
        try:
            user_input = input("\n请选择要查看的回放文件 (输入编号，或'q'退出): ")
            
            if user_input.lower() == 'q':
                return None
            
            if user_input.isdigit():
                index = int(user_input) - 1
                if 0 <= index < len(replay_files):
                    return replay_files[index]
            
            print("无效的选择，请重新输入。")
            
        except KeyboardInterrupt:
            return None
        except Exception as e:
            print(f"输入错误: {str(e)}")
            return None


def run_replay_mode(args):
    """运行回放模式。
    
    参数:
        args: 命令行参数
    """
    # 如果是web模式，不需要指定文件
    if args.replay_format == 'web':
        # 查找可能的回放目录
        possible_dirs = [
            os.path.join(args.output_dir, 'replays'),
            args.output_dir,
            os.path.join(args.output_dir, '*/replays'),
            os.path.join(args.output_dir, '*')
        ]
        
        replay_dir = None
        
        for dir_pattern in possible_dirs:
            if '*' in dir_pattern:
                # 使用glob查找匹配的目录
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
                # 直接检查目录
                if os.path.isdir(dir_pattern):
                    if list_replay_files(dir_pattern):
                        replay_dir = dir_pattern
                        break
            
            if replay_dir:
                break
        
        if not replay_dir:
            # 使用默认目录
            replay_dir = os.path.join(args.output_dir, 'replays')
            os.makedirs(replay_dir, exist_ok=True)
        
        # 启动Web服务器
        try:
            from visualization.web_visualizer import WebVisualizer
            visualizer = WebVisualizer(replay_dir, args.port)
            visualizer.start_server()
        except ImportError:
            print("错误：Web可视化模块不可用。")
            print("请检查visualization模块是否安装。")
            sys.exit(1)
        
        print(f"Web可视化服务器已启动，请访问: http://localhost:{args.port}/")
        print("您可以在页面上选择要查看的回放文件。")
        print("按Ctrl+C终止服务器...")
        
        # 保持服务器运行
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n正在关闭服务器...")
        finally:
            visualizer.stop_server()
    
    else:  # terminal模式
        # 如果直接指定了文件
        if args.replay_file:
            if not os.path.exists(args.replay_file):
                print(f"错误：文件不存在: {args.replay_file}")
                sys.exit(1)
            
            replay_file = args.replay_file
        else:
            # 查找回放文件
            replay_dir = args.output_dir
            
            # 检查不同可能的目录结构
            possible_dirs = [
                os.path.join(replay_dir, 'replays'),
                replay_dir,
                os.path.join(replay_dir, '*/replays'),
                os.path.join(replay_dir, '*')
            ]
            
            replay_files = []
            
            for dir_pattern in possible_dirs:
                if '*' in dir_pattern:
                    # 使用glob查找匹配的目录
                    matched_dirs = glob.glob(dir_pattern)
                    for matched_dir in matched_dirs:
                        if os.path.isdir(matched_dir):
                            files = list_replay_files(matched_dir)
                            replay_files.extend(files)
                else:
                    # 直接检查目录
                    if os.path.isdir(dir_pattern):
                        files = list_replay_files(dir_pattern)
                        replay_files.extend(files)
            
            # 去重
            replay_files = list(set(replay_files))
            
            if not replay_files:
                print(f"在 {replay_dir} 及其子目录中未找到回放文件。")
                sys.exit(1)
            
            # 选择回放文件
            replay_file = select_replay_file(replay_files)
            
            if replay_file is None:
                print("取消查看回放。")
                sys.exit(0)
        
        print(f"\n正在查看回放文件: {replay_file}")
        
        try:
            from visualization.replay_visualizer import TerminalVisualizer
            visualizer = TerminalVisualizer(replay_file)
            visualizer.start()
        except KeyboardInterrupt:
            print("\n用户中断，退出。")
        except ImportError:
            print("错误：终端可视化模块不可用。")
            print("请检查visualization模块是否安装。")
            sys.exit(1)
        except Exception as e:
            print(f"可视化错误: {str(e)}")
            sys.exit(1)


def debug_model(config: Dict[str, Any], model_path: str, output_dir: str, device: torch.device, num_episodes: int = 1):
    """详细调试RL模型的决策过程。
    
    参数:
        config: 配置字典
        model_path: 模型路径
        output_dir: 输出目录
        device: 计算设备
        num_episodes: 调试回合数，默认为1
    
    返回:
        Dict[str, Any]: 评估指标摘要
    """
    # 创建评估器
    evaluator = Evaluator(config, output_dir, model_path, device)
    
    # 创建调试日志文件
    debug_log_path = os.path.join(output_dir, "debug_decision_process.log")
    with open(debug_log_path, "w") as f:
        # 重定向标准输出到文件
        original_stdout = sys.stdout
        sys.stdout = f
        
        print(f"=== 调试RL模型: {model_path} ===")
        print(f"设备: {device}")
        print("\n=== 环境配置 ===")
        print(f"节点数量: {len(evaluator.env.cluster.nodes)}")
        print(f"节点配置:")
        for i, node in enumerate(evaluator.env.cluster.nodes):
            print(f"  Node-{i}: CPU={node.cpu_capacity}, Memory={node.memory_capacity}, GPU={node.gpu_capacity}")
        
        print(f"\nPod数量: {len(evaluator.env.cluster.pods)}")
        print(f"Pod配置:")
        for i, pod in enumerate(evaluator.env.cluster.pods):
            print(f"  Pod-{i}: CPU={pod.cpu_request}, Memory={pod.memory_request}, GPU={pod.gpu_request}")
        
        print("\n=== 开始详细评估 ===")
        detailed_results = []
        
        for episode in range(num_episodes):
            print(f"\n[Episode {episode+1}/{num_episodes}]")
            # 在渲染模式下评估单个回合，详细记录决策过程
            episode_metrics = evaluator._evaluate_episode(render=True)
            detailed_results.append(episode_metrics)
            
            print(f"\n回合结果:")
            print(f"  奖励: {episode_metrics['reward']:.2f}")
            print(f"  GPU分配率: {episode_metrics['gpu_allocation_rate']:.2f}")
            print(f"  Pod成功率: {episode_metrics['pod_success_rate']:.2f}")
        
        # 计算平均指标
        avg_reward = sum(r['reward'] for r in detailed_results) / len(detailed_results)
        avg_gpu_rate = sum(r['gpu_allocation_rate'] for r in detailed_results) / len(detailed_results)
        avg_pod_rate = sum(r['pod_success_rate'] for r in detailed_results) / len(detailed_results)
        
        print("\n=== 总体评估结果 ===")
        print(f"平均奖励: {avg_reward:.2f}")
        print(f"平均GPU分配率: {avg_gpu_rate:.2f}")
        print(f"平均Pod成功率: {avg_pod_rate:.2f}")
        
        # 还原标准输出
        sys.stdout = original_stdout
    
    print(f"详细调试日志已保存到: {debug_log_path}")
    
    # 返回评估摘要
    return {
        'reward': avg_reward,
        'gpu_allocation_rate': avg_gpu_rate,
        'pod_success_rate': avg_pod_rate
    }


def main():
    """主函数。"""
    # 解析命令行参数
    args = parse_args()
    
    # 验证参数组合
    if args.no_timestamp:
        if args.output_dir == 'output':  # 默认值
            print("错误：使用 --no-timestamp 参数时必须显式指定 --output-dir 参数")
            print("示例：python run.py --mode train --output-dir my_results --no-timestamp")
            sys.exit(1)
    
    # 如果是replay模式，直接运行回放功能
    if args.mode == 'replay':
        run_replay_mode(args)
        return
    
    # 其他模式需要加载配置
    
    # 设置随机种子
    set_random_seed(args.seed)
    
    # 加载配置
    config = load_config(args.config)
    
    # ===== 关键修改：确保种子被传递到配置中 =====
    config['seed'] = args.seed
    print(f"[run.py] 将种子 {args.seed} 添加到配置中")
    
    # 获取计算设备
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # 创建输出目录
    output_dir = create_output_dir(args.output_dir, args.mode, use_timestamp=not args.no_timestamp)
    print(f"Output directory: {output_dir}")
    
    # 保存配置
    save_config(config, output_dir)
    
    # 根据模式运行
    if args.mode == 'train':
        # 创建训练器
        trainer = Trainer(config, output_dir, device, args.episodes)
        
        # 开始训练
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
            # 使用详细调试模式
            print("\n开始详细调试模式...")
            eval_results = debug_model(
                config=config,
                model_path=args.model,
                output_dir=output_dir,
                device=device,
                num_episodes=args.episodes or 1
            )
        else:
            # 创建评估器
            evaluator = Evaluator(config, output_dir, args.model, device)
            
            # 开始评估
            eval_results = evaluator.evaluate(
                episodes=args.episodes or 10,
                render=args.render,
                detailed=True,  # 设置为True以获取更多分析数据
                enable_replay=args.replay,  # 启用回放功能
                replay_format=args.replay_format  # 设置回放格式
            )
        
        print(f"\nTest results:")
        print(f"Average reward: {eval_results['reward']:.2f}")
        print(f"Average GPU allocation rate: {eval_results['gpu_allocation_rate']:.2f}")
        print(f"Average Pod success rate: {eval_results['pod_success_rate']:.2f}")
        
    elif args.mode == 'compare':
        if args.baseline:
            # Baseline模式：不需要model，直接评估所有baseline策略
            evaluator = Evaluator(config, output_dir, baseline_only=True, device=device)
            
            # 开始比较（只评估baseline策略）
            compare_results = evaluator.compare_baselines_only(
                episodes=args.episodes or 5,
                detailed=True,
                enable_replay=args.replay,
                replay_format=args.replay_format,
                strategies=args.strategies.split(',') if args.strategies else None
            )
        else:
            # 正常模式：需要model
            if not args.model:
                raise ValueError("Model path is required for compare mode (or use --baseline)")
            
            # 创建评估器
            evaluator = Evaluator(config, output_dir, args.model, device)
            
            # 解析策略列表
            strategies = None
            if args.strategies:
                # 移除空字符串，去除前后空格
                strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
                
                # 如果分割后是空列表，设为None表示使用所有策略
                if not strategies:
                    strategies = None
                else:
                    print(f"将评估以下策略: {', '.join(strategies)}")

            # 开始比较
            compare_results = evaluator.compare_with_baselines(
                episodes=args.episodes or 5,
                detailed=True,  # 设置为True以获取更多分析数据
                enable_replay=args.replay,  # 启用回放功能
                replay_format=args.replay_format,  # 设置回放格式
                strategies=strategies  # 指定要评估的策略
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