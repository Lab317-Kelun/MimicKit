# ============================================
# MimicKit 主运行脚本
# ============================================
# 这是整个训练/测试流程的入口文件
# 功能：解析参数 -> 构建环境 -> 构建智能体 -> 训练/测试
# ============================================

import numpy as np
import os
import shutil
import sys
import time

import envs.env_builder as env_builder  # 环境构建器，根据yaml配置创建环境
import learning.agent_builder as agent_builder  # 智能体构建器，根据yaml配置创建AMP智能体
import util.arg_parser as arg_parser  # 参数解析器，处理命令行和文件参数
from util.logger import Logger  # 日志记录器
import util.mp_util as mp_util  # 多进程工具，用于分布式训练
import util.util as util  # 工具函数

import torch

def set_np_formatting():
    """设置numpy的打印格式，用于调试时查看数组内容"""
    np.set_printoptions(edgeitems=30, infstr='inf',
                        linewidth=4000, nanstr='nan', precision=2,
                        suppress=False, threshold=10000, formatter=None)
    return

def load_args(argv):
    """
    加载训练参数
    参数来源优先级：命令行参数 > arg_file文件 > 默认值
    
    Args:
        argv: 命令行参数列表（sys.argv）
    
    Returns:
        args: 参数解析器对象，包含所有配置参数
    """
    args = arg_parser.ArgParser()
    args.load_args(argv[1:])  # 先加载命令行参数（跳过argv[0]即脚本名）

    arg_file = args.parse_string("arg_file", "")
    if (arg_file != ""):
        # 如果指定了arg_file，从文件加载参数（如args/amp_g1_args.txt）
        succ = args.load_file(arg_file)
        assert succ, Logger.print("Failed to load args from: " + arg_file)

    return args

def build_env(args, num_envs, device, visualize):
    """
    构建训练环境
    
    Args:
        args: 参数解析器
        num_envs: 并行环境数量（如4096）
        device: 计算设备（"cuda:0"或"cpu"）
        visualize: 是否可视化（True/False）
    
    Returns:
        env: 环境对象（AMPEnv），包含G1机器人和物理仿真
    """
    env_file = args.parse_string("env_config")  # 从参数中读取环境配置文件路径
    env = env_builder.build_env(env_file, num_envs, device, visualize)
    # 根据yaml配置创建环境，加载G1模型、动作数据、设置奖励函数等
    return env

def build_agent(agent_file, env, device):
    """
    构建AMP智能体（包含Actor、Critic、Discriminator三个网络）
    
    Args:
        agent_file: 智能体配置文件路径（如data/agents/amp_g1_agent.yaml）
        env: 环境对象，用于获取观测空间和动作空间维度
        device: 计算设备
    
    Returns:
        agent: AMP智能体对象，包含策略网络、价值网络、鉴别器网络
    """
    agent = agent_builder.build_agent(agent_file, env, device)
    return agent

def train(agent, max_samples, out_model_file, int_output_dir, logger_type, log_file):
    """
    开始训练
    
    Args:
        agent: AMP智能体对象
        max_samples: 最大训练样本数（达到此数量后停止训练）
        out_model_file: 输出模型文件路径（如output/model.pt）
        int_output_dir: 中间输出目录（用于保存检查点）
        logger_type: 日志记录器类型（"tb"=TensorBoard, "wandb"=Weights&Biases）
        log_file: 文本日志文件路径（如output/log.txt）
    """
    agent.train_model(max_samples=max_samples, out_model_file=out_model_file, 
                      int_output_dir=int_output_dir, logger_type=logger_type,
                      log_file=log_file)
    return

def test(agent, test_episodes):
    """
    测试训练好的模型
    
    Args:
        agent: AMP智能体对象（已加载训练好的模型）
        test_episodes: 测试回合数
    
    Returns:
        result: 测试结果字典，包含平均奖励、平均回合长度等
    """
    result = agent.test_model(num_episodes=test_episodes)
    Logger.print("Mean Return: {}".format(result["mean_return"]))
    Logger.print("Mean Episode Length: {}".format(result["mean_ep_len"]))
    Logger.print("Episodes: {}".format(result["num_eps"]))
    return result

def create_output_dirs(out_model_file, int_output_dir):
    """
    创建输出目录（仅在主进程中创建，避免多进程冲突）
    
    Args:
        out_model_file: 模型文件路径，其目录会被创建
        int_output_dir: 中间输出目录路径
    """
    if (mp_util.is_root_proc()):  # 只在主进程（rank 0）中创建
        output_dir = os.path.dirname(out_model_file)
        if (output_dir != "" and (not os.path.exists(output_dir))):
            os.makedirs(output_dir, exist_ok=True)
        
        if (int_output_dir != "" and (not os.path.exists(int_output_dir))):
            os.makedirs(int_output_dir, exist_ok=True)
    return

def copy_file_to_dir(in_path, out_filename, output_dir):
    """
    复制配置文件到输出目录（用于记录训练配置，方便复现）
    
    Args:
        in_path: 源文件路径（如env_config.yaml）
        out_filename: 目标文件名
        output_dir: 输出目录
    """
    out_file = os.path.join(output_dir, out_filename)
    shutil.copy(in_path, out_file)
    return

def set_rand_seed(args):
    """
    设置随机种子，确保实验可复现
    
    如果参数中指定了rand_seed，使用指定值；否则使用当前时间
    多进程训练时，每个进程的种子会加上进程rank的偏移量
    """
    rand_seed_key = "rand_seed"

    if (args.has_key(rand_seed_key)):
        rand_seed = args.parse_int(rand_seed_key)
    else:
        rand_seed = np.uint64(time.time() * 256)  # 使用当前时间作为种子
        
    rand_seed += np.uint64(41 * mp_util.get_proc_rank())  # 多进程时每个进程种子不同
    print("Setting seed: {}".format(rand_seed))
    util.set_rand_seed(rand_seed)
    return

def run(rank, num_procs, device, master_port, args):
    """
    单个进程/GPU的训练/测试主函数
    
    Args:
        rank: 进程编号（0为主进程，1+为工作进程）
        num_procs: 总进程数（num_workers）
        device: 当前进程使用的计算设备（如"cuda:0"）
        master_port: 多进程通信的主端口号
        args: 参数解析器对象
    """
    # ========== 解析训练参数 ==========
    mode = args.parse_string("mode", "train")  # "train"或"test"
    num_envs = args.parse_int("num_envs", 1)  # 并行环境数量（如4096）
    visualize = args.parse_bool("visualize", True)  # 是否可视化
    logger_type = args.parse_string("logger", "tb")  # 日志类型："tb"或"wandb"
    log_file = args.parse_string("log_file", "output/log.txt")  # 文本日志路径
    out_model_file = args.parse_string("out_model_file", "output/model.pt")  # 模型保存路径
    int_output_dir = args.parse_string("int_output_dir", "")  # 中间输出目录
    model_file = args.parse_string("model_file", "")  # 测试时加载的模型文件路径

    # ========== 初始化多进程环境 ==========
    mp_util.init(rank, num_procs, device, master_port)
    # 设置进程间通信、设备分配等

    # ========== 设置随机种子和numpy格式 ==========
    set_rand_seed(args)
    set_np_formatting()

    # ========== 创建输出目录 ==========
    create_output_dirs(out_model_file, int_output_dir)

    # ========== 构建环境和智能体 ==========
    env = build_env(args, num_envs, device, visualize)
    # 创建AMP环境，加载G1模型、动作数据、设置奖励函数等
    
    out_model_dir = os.path.dirname(out_model_file)
    agent_file = args.parse_string("agent_config")  # 智能体配置文件路径
    agent = build_agent(agent_file, env, device)
    # 创建AMP智能体，包含Actor、Critic、Discriminator三个网络

    # ========== 加载预训练模型（测试或继续训练时） ==========
    if (model_file != ""):
        agent.load(model_file)  # 加载已训练的模型参数

    # ========== 训练或测试 ==========
    if (mode == "train"):
        # 训练模式：保存配置文件并开始训练
        env_file = args.parse_string("env_config")
        copy_file_to_dir(env_file, "env_config.yaml", out_model_dir)
        copy_file_to_dir(agent_file, "agent_config.yaml", out_model_dir)
        # 将环境配置和智能体配置复制到输出目录，方便后续复现实验

        max_samples = args.parse_int("max_samples", np.iinfo(np.int64).max)
        # 最大训练样本数，默认是最大整数（几乎不限制）
        
        train(agent=agent, max_samples=max_samples, out_model_file=out_model_file, 
              int_output_dir=int_output_dir, logger_type=logger_type, log_file=log_file)
        # 开始训练循环：
        # 1. 收集经验数据（环境交互）
        # 2. 训练Discriminator（学习区分真实动作和生成动作）
        # 3. 训练Actor和Critic（使用PPO算法，奖励来自Discriminator）
        # 4. 定期保存模型和日志
    elif (mode == "test"):
        # 测试模式：评估模型性能
        test_episodes = args.parse_int("test_episodes", np.iinfo(np.int64).max)
        test(agent=agent, test_episodes=test_episodes)
    else:
        assert(False), "Unsupported mode: {}".format(mode)

    return

def main(argv):
    """
    主函数：处理多进程/多GPU训练的启动
    
    Args:
        argv: 命令行参数列表（sys.argv）
    """
    root_rank = 0  # 主进程编号
    args = load_args(argv)  # 加载所有参数
    
    # ========== 解析多进程相关参数 ==========
    master_port = args.parse_int("master_port", None)  # 多进程通信端口
    num_workers = args.parse_int("num_workers", 1)  # 工作进程数（1=单进程，2+=多进程）
    device = args.parse_string("device", "cuda:0")  # 计算设备
    assert(num_workers > 0)
    
    # 如果未指定端口，随机选择一个（6000-6999范围）
    if (master_port is None):
        master_port = np.random.randint(6000, 7000)

    # ========== 设置多进程启动方式 ==========
    torch.multiprocessing.set_start_method("spawn")
    # "spawn"方式：每个进程独立启动，适合CUDA多GPU训练

    # ========== 启动工作进程 ==========
    processes = []
    for i in range(num_workers - 1):
        rank = i + 1  # 工作进程编号（1, 2, 3, ...）
        if ("cuda" in device):
            curr_device = "cuda:" + str(rank)  # 多GPU时，每个进程使用不同的GPU
        else:
            curr_device = device  # CPU模式时，所有进程共享CPU

        # 创建工作进程
        proc = torch.multiprocessing.Process(target=run, args=[rank, num_workers, curr_device, master_port, args])
        proc.start()
        processes.append(proc)

    # ========== 主进程也执行训练 ==========
    if (num_workers > 1 and "cuda" in device):
        curr_device = "cuda:" + str(root_rank)  # 主进程使用cuda:0
    else:
        curr_device = device
    
    run(root_rank, num_workers, curr_device, master_port, args)
    # 主进程也参与训练（不浪费GPU资源）

    # ========== 等待所有工作进程完成 ==========
    for proc in processes:
        proc.join()  # 等待进程结束
       
    return

if __name__ == "__main__":
    main(sys.argv)
