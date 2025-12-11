"""Config for AirCombat Environment"""

import argparse  # 导入argparse模块，用于处理命令行参数
from tokenize import group  # 导入group函数，用于分词处理

def get_config():  # 定义获取配置的主函数
    """  # 函数文档字符串开始
    Get the config parameters of the experiment, including:  # 获取实验配置参数，包括：
        --env-name <str>  # 环境名称参数
            environment name (default "CloseAirCombat")  # 默认环境名为"CloseAirCombat"
        --algorithm-name <str>  # 算法名称参数
            algorithm name (default "ppo")  # 默认算法名为"ppo"
        --seed <int>  # 随机种子参数
            random seed for numpy/torch (default 1)  # numpy/torch的随机种子默认为1
        --cuda  # CUDA使用参数
            by default True, will use GPU to train; or else will use CPU;  # 默认True，使用GPU训练；否则使用CPU
        --n-training-threads <int>  # 训练线程数参数
            Number of torch threads for training (default 1)  # 训练使用的torch线程数，默认为1
        --n-rollout-threads <int>  # 回放缓冲线程数参数
            Number of parallel envs for training rollout (default 1)  # 训练回放使用的并行环境数，默认为1
        --num-env-steps <int>  # 环境步数参数
            Number of environment steps to train (default 10e6)  # 训练的环境步数，默认为10e6
        
        more parameters see _get_xxx_config() below.  # 更多参数见下面的_get_xxx_config()函数
    """  # 函数文档字符串结束
    # 创建参数解析器对象
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)  # 创建ArgumentParser实例，使用RawDescriptionHelpFormatter格式化帮助信息
    
    group = parser.add_argument_group("Environment parameters")  # 添加环境参数组
    group.add_argument("--env-name", type=str, default="CloseAirCombat-v0", help="environment name (default \"CloseAirCombat-v0\")")  # 添加环境名称参数，类型为字符串，默认值为"CloseAirCombat-v0"，帮助信息说明环境名称参数含义
    group.add_argument("--algorithm-name", type=str, default="ppo", help="Algorithm name (default \"ppo\")")  # 添加算法名称参数，类型为字符串，默认值为"ppo"，帮助信息说明算法名称参数含义
    group.add_argument("--seed", type=int, default=1, help="Random seed for numpy/torch (default 1)")  # 添加随机种子参数，类型为整数，默认值为1，帮助信息说明随机种子参数含义
    group.add_argument("--cuda", action='store_false', default=True, help="By default True, will use GPU to train; or else will use CPU")  # 添加CUDA使用参数，action为store_false，默认值为True,帮助信息说明CUDA使用参数含义
    group.add_argument("--n-training-threads", type=int, default=1, help="Number of torch threads for training (default 1)")  # 添加训练线程数参数，类型为整数，默认值为1, 帮助信息说明训练线程数参数含义
    group.add_argument("--n-rollout-threads", type=int, default=32, help="Number of parallel envs for training rollout (default 32)")  # 添加回放缓冲线程数参数，类型为整数，默认值为32,帮助信息说明回放缓冲线程数参数含义
    group.add_argument("--num-env-steps", type=int, default=10e6, help="Number of environment steps to train (default 10e6)")  # 添加环境步数参数，类型为整数，默认值为10e6,帮助信息说明环境步数参数含义
    
    # 调用各个配置函数添加更多参数
    _get_prepare_config(parser)  # 调用_get_prepare_config函数添加准备阶段配置参数
    _get_replaybuffer_config(parser)  # 调用_get_replaybuffer_config函数添加回放缓冲区配置参数
    _get_network_config(parser)  # 调用_get_network_config函数添加网络配置参数
    _get_recurrent_config(parser)  # 调用_get_recurrent_config函数添加循环网络配置参数
    _get_optimizer_config(parser)  # 调用_get_optimizer_config函数添加优化器配置参数
    _get_ppo_config(parser)  # 调用_get_ppo_config函数添加PPO算法配置参数
    _get_selfplay_config(parser)  # 调用_get_selfplay_config函数添加自对弈配置参数
    _get_save_config(parser)  # 调用_get_save_config函数添加保存配置参数
    _get_log_config(parser)  # 调用_get_log_config函数添加日志配置参数
    _get_eval_config(parser)  # 调用_get_eval_config函数添加评估配置参数
    _get_render_config(parser)  # 调用_get_render_config函数添加渲染配置参数
    
    # 返回配置好的参数解析器
    return parser  # 返回配置好的参数解析器对象


def _get_prepare_config(parser: argparse.ArgumentParser):  # 定义获取准备阶段配置的函数
    """  # 函数文档字符串开始
    Prepare parameters:  # 准备阶段参数：
        --model-dir <str>  # 模型目录参数
            by default None. load model path for rendering evaluation and continue training  # 默认None，加载模型路径用于渲染评估和继续训练
        --load-step <int>  # 加载步数参数
            by default 0. load model at load-step's epoch  # 默认0,在指定步数加载模型
        --render-interval <int>  # 渲染间隔参数
            by default render every epoch  # 默认每轮都渲染
        --use-evaluation  # 使用评估参数
            by default True. render the env evaluation  # 默认True,渲染环境评估
    """  # 函数文档字符串结束
    # 添加准备阶段参数组
    group = parser.add_argument_group("Prepare parameters")  # 添加准备阶段参数组
    group.add_argument("--model-dir", type=str, default=None, help="by default None. load model path for rendering evaluation and continue training")  # 添加模型目录参数，类型为字符串，默认值为None,帮助信息说明模型目录参数含义
    group.add_argument("--load-step", type=int, default=0, help="by default 0. load model at load-step's epoch")  # 添加加载步数参数，类型为整数，默认值为0,帮助信息说明加载步数参数含义
    group.add_argument("--render-interval", type=int, default=1, help="by default render every epoch")  # 添加渲染间隔参数，类型为整数，默认值为1,帮助信息说明渲染间隔参数含义
    group.add_argument("--use-evaluation", action='store_false', default=True, help="by default True. render the env evaluation")  # 添加使用评估参数，action为store_false，默认值为True, 帮助信息说明使用评估参数含义
    return parser  # 返回配置好的参数解析器对象


def _get_replaybuffer_config(parser: argparse.ArgumentParser):  # 定义获取回放缓冲区配置的函数
    """  # 函数文档字符串开始
    Replay Buffer parameters:  # 回放缓冲区参数：
        --episode-length <int>  # 片段长度参数
            the lengths of episodes. (default 400)  # 片段长度，默认400
        --buffer-size <int>  # 缓冲区大小参数
            maximum storage in the buffer. (default 200)  # 缓冲区最大存储量，默认200
        --use-proper-time-limits  # 使用适当时间限制参数
            compute returns taking into account time limits (default False)  # 考虑时间限制计算回报，默认False
        --use-gae  # 使用GAE参数
            Whether to use generalized advantage estimation (default True)  # 是否使用广义优势估计，默认True
        --gae-lambda <float>  # GAE lambda参数
            gae lambda parameter (default: 0.95)  # GAE lambda参数值，默认0.95
        --gamma <float>  # 折扣因子参数
            discount factor (default: 0.99)  # 折扣因子，默认0.99
    """  # 函数文档字符串结束
    group = parser.add_argument_group("Replay Buffer parameters")  # 添加回放缓冲区参数组
    group.add_argument("--episode-length", type=int, default=400, help="the lengths of episodes. (default 400)")  # 添加片段长度参数，类型为整数，默认值为400，帮助信息说明片段长度参数含义
    group.add_argument("--buffer-size", type=int, default=200, help="maximum storage in the buffer. (default 200)")  # 添加缓冲区大小参数，类型为整数，默认值为200，帮助信息说明缓冲区大小参数含义
    group.add_argument("--use-proper-time-limits", action='store_true', default=False, help='compute returns taking into account time limits')  # 添加使用适当时间限制参数，action为store_true，默认值为False，帮助信息说明使用适当时间限制参数含义
    group.add_argument("--use-gae", action='store_false', default=True, help='Whether to use generalized advantage estimation')  # 添加使用GAE参数，action为store_false，默认值为True，帮助信息说明使用GAE参数含义
    group.add_argument("--gae-lambda", type=float, default=0.95, help='gae lambda parameter (default: 0.95)')  # 添加GAE lambda参数，类型为浮点数，默认值为0.95，帮助信息说明GAE lambda参数含义
    group.add_argument("--gamma", type=float, default=0.99, help='discount factor (default: 0.99)')  # 添加折扣因子参数，类型为浮点数，默认值为0.99，帮助信息说明折扣因子参数含义
    return parser  # 返回配置好的参数解析器对象


def _get_network_config(parser: argparse.ArgumentParser):  # 定义获取网络配置的函数
    """  # 函数文档字符串开始
    Network parameters:  # 网络参数：
        --hidden-size <str>  # 隐藏层大小参数
            dimension of hidden layers for mlp pre-process networks (default '128 128')  # MLP预处理网络隐藏层维度，默认'128 128'
        --act-hidden-size <int>  # 动作隐藏层大小参数
            dimension of hidden layers for actlayer (default '128 128')  # 动作层隐藏层维度，默认'128 128'
        --activation-id  # 激活函数ID参数
            choose 0 to use Tanh, 1 to use ReLU, 2 to use LeakyReLU, 3 to use ELU (default 1)  # 选择激活函数：0-Tanh,1-ReLU,2-LeakyReLU,3-ELU，默认1
        --use-feature-normalization  # 使用特征归一化参数
            by default False, otherwise apply LayerNorm to normalize feature extraction inputs.  # 默认False，否则应用LayerNorm归一化特征提取输入
        --gain  # 增益参数
            by default 0.01, use the gain # of last action layer (default 0.01)  # 默认0.01，最后动作层的增益值
        --use-prior  # 使用先验参数
            Whether to use prior hunman info to update network, use only on missile shoot task (default False)  # 是否使用先验人类信息更新网络，仅用于导弹射击任务，默认False
    """  # 函数文档字符串结束
    group = parser.add_argument_group("Network parameters")  # 添加网络参数组
    group.add_argument("--hidden-size", type=str, default='128 128', help="Dimension of hidden layers for mlp pre-process networks (default '128 128')")  # 添加隐藏层大小参数，类型为字符串，默认值为'128 128'，帮助信息说明隐藏层大小参数含义
    group.add_argument("--act-hidden-size", type=str, default='128 128', help="Dimension of hidden layers for actlayer (default '128 128')")  # 添加动作隐藏层大小参数，类型为字符串，默认值为'128 128'，帮助信息说明动作隐藏层大小参数含义
    group.add_argument("--activation-id", type=int, default=1, help="Choose 0 to use Tanh, 1 to use ReLU, 2 to use LeakyReLU, 3 to use ELU (default 1)")  # 添加激活函数ID参数，类型为整数，默认值为1，帮助信息说明激活函数ID参数含义
    group.add_argument("--use-feature-normalization", action='store_true', default=False, help="Whether to apply LayerNorm to the feature extraction inputs")  # 添加使用特征归一化参数，action为store_true，默认值为False，帮助信息说明使用特征归一化参数含义
    group.add_argument("--gain", type=float, default=0.01, help="The gain # of last action layer")  # 添加增益参数，类型为浮点数，默认值为0.01，帮助信息说明增益参数含义
    group.add_argument("--use-prior", action='store_true', default=False, help="Whether to use prior hunman info to update network, use only on missile shoot task")  # 添加使用先验参数，action为store_true，默认值为False，帮助信息说明使用先验参数含义
    return parser  # 返回配置好的参数解析器对象


def _get_recurrent_config(parser: argparse.ArgumentParser):  # 定义获取循环网络配置的函数
    """  # 函数文档字符串开始
    Recurrent parameters:  # 循环网络参数：
        --use-recurrent-policy  # 使用循环策略参数
            by default, use Recurrent Policy. If set, do not use. (default True)  # 默认使用循环策略，如果设置则不使用，默认True
        --recurrent-hidden-size <int>  # 循环隐藏层大小参数
            Dimension of hidden layers for recurrent layers (default 128).  # 循环层隐藏层维度，默认128
        --recurrent-hidden-layers <int>  # 循环隐藏层数参数
            The number of recurrent layers (default 1).  # 循环层数量，默认1
        --data-chunk-length <int>  # 数据块长度参数
            Time length of chunks used to train a recurrent_policy, default 10.  # 用于训练循环策略的数据块时间长度，默认10
    """  # 函数文档字符串结束
    group = parser.add_argument_group("Recurrent parameters")  # 添加循环网络参数组
    group.add_argument("--use-recurrent-policy", action='store_false', default=True, help='Whether to use a recurrent policy')  # 添加使用循环策略参数，action为store_false，默认值为True，帮助信息说明使用循环策略参数含义
    group.add_argument("--recurrent-hidden-size", type=int, default=128, help="Dimension of hidden layers for recurrent layers (default 128)")  # 添加循环隐藏层大小参数，类型为整数，默认值为128，帮助信息说明循环隐藏层大小参数含义
    group.add_argument("--recurrent-hidden-layers", type=int, default=1, help="The number of recurrent layers (default 1)")  # 添加循环隐藏层数参数，类型为整数，默认值为1，帮助信息说明循环隐藏层数参数含义
    group.add_argument("--data-chunk-length", type=int, default=10, help="Time length of chunks used to train a recurrent_policy (default 10)")  # 添加数据块长度参数，类型为整数，默认值为10，帮助信息说明数据块长度参数含义
    return parser  # 返回配置好的参数解析器对象


def _get_optimizer_config(parser: argparse.ArgumentParser):  # 定义获取优化器配置的函数
    """  # 函数文档字符串开始
    Optimizer parameters:  # 优化器参数：
        --lr <float>  # 学习率参数
            learning rate parameter (default: 5e-4, fixed).  # 学习率参数，默认5e-4，固定值
    """  # 函数文档字符串结束
    group = parser.add_argument_group("Optimizer parameters")  # 添加优化器参数组
    group.add_argument("--lr", type=float, default=5e-4, help='learning rate (default: 5e-4)')  # 添加学习率参数，类型为浮点数，默认值为5e-4，帮助信息说明学习率参数含义
    return parser  # 返回配置好的参数解析器对象


def _get_ppo_config(parser: argparse.ArgumentParser):  # 定义获取PPO算法配置的函数
    """  # 函数文档字符串开始
    PPO parameters:  # PPO算法参数：
        --ppo-epoch <int>  # PPO迭代次数参数
            number of ppo epochs (default: 10)  # PPO迭代次数，默认10
        --clip-param <float>  # 裁剪参数
            ppo clip parameter (default: 0.2)  # PPO裁剪参数，默认0.2
        --use-clipped-value-loss  # 使用裁剪价值损失参数
            by default false. If set, clip value loss. (default False)  # 默认false，如果设置则裁剪价值损失，默认False
        --num-mini-batch <int>  # 小批量数量参数
            number of batches for ppo (default: 1)  # PPO的小批量数量，默认1
        --value-loss-coef <float>  # 价值损失系数参数
            ppo value loss coefficient (default: 1)  # PPO价值损失系数，默认1
        --entropy-coef <float>  # 熵系数参数
            ppo entropy term coefficient (default: 0.01)  # PPO熵项系数，默认0.01
        --use-max-grad-norm  # 使用最大梯度范数参数
            by default, use max norm of gradients. If set, do not use. (default True)  # 默认使用梯度的最大范数，如果设置则不使用，默认True
        --max-grad-norm <float>  # 最大梯度范数参数
            max norm of gradients (default: 0.5)  # 梯度的最大范数，默认0.5
    """  # 函数文档字符串结束
    group = parser.add_argument_group("PPO parameters")  # 添加PPO参数组
    group.add_argument("--ppo-epoch", type=int, default=10, help='number of ppo epochs (default: 10)')  # 添加PPO迭代次数参数，类型为整数，默认值为10，帮助信息说明PPO迭代次数参数含义
    group.add_argument("--clip-param", type=float, default=0.2, help='ppo clip parameter (default: 0.2)')  # 添加裁剪参数，类型为浮点数，默认值为0.2，帮助信息说明裁剪参数含义
    group.add_argument("--use-clipped-value-loss", action='store_true', default=False, help="By default false. If set, clip value loss.")  # 添加使用裁剪价值损失参数，action为store_true，默认值为False，帮助信息说明使用裁剪价值损失参数含义
    group.add_argument("--num-mini-batch", type=int, default=1, help='number of batches for ppo (default: 1)')  # 添加小批量数量参数，类型为整数，默认值为1，帮助信息说明小批量数量参数含义
    group.add_argument("--value-loss-coef", type=float, default=1, help='ppo value loss coefficient (default: 1)')  # 添加价值损失系数参数，类型为浮点数，默认值为1，帮助信息说明价值损失系数参数含义
    group.add_argument("--entropy-coef", type=float, default=0.01, help='entropy term coefficient (default: 0.01)')  # 添加熵系数参数，类型为浮点数，默认值为0.01，帮助信息说明熵系数参数含义
    group.add_argument("--use-max-grad-norm", action='store_false', default=True, help="By default, use max norm of gradients. If set, do not use.")  # 添加使用最大梯度范数参数，action为store_false，默认值为True，帮助信息说明使用最大梯度范数参数含义
    group.add_argument("--max-grad-norm", type=float, default=2, help='max norm of gradients (default: 2)')  # 添加最大梯度范数参数，类型为浮点数，默认值为2，帮助信息说明最大梯度范数参数含义
    return parser  # 返回配置好的参数解析器对象


def _get_selfplay_config(parser: argparse.ArgumentParser):  # 定义获取自对弈配置的函数
    """  # 函数文档字符串开始
    Selfplay parameters:  # 自对弈参数：
        --use-selfplay  # 使用自对弈参数
            by default false. If set, use selfplay algorithms. (default False)  # 默认false，如果设置则使用自对弈算法，默认False
        --selfplay-algorithm <str>  # 自对弈算法参数
            specifiy the selfplay algorithm, including `["sp", "fsp"]` (default 'sp')  # 指定自对弈算法，包括["sp", "fsp"]，默认'sp'
        --n-choose-opponents <int>  # 选择对手数量参数
            number of different opponents chosen for rollout. (default 1)  # 回放时选择的不同对手数量，默认1
        --init-elo <float>  # 初始ELO分数参数
            initial ELO for policy performance. (default 1000.0)  # 策略性能的初始ELO分数，默认1000.0
    """  # 函数文档字符串结束
    group = parser.add_argument_group("Selfplay parameters")  # 添加自对弈参数组
    group.add_argument("--use-selfplay", action='store_true', default=False, help="By default false. If set, use selfplay algorithms.")  # 添加使用自对弈参数，action为store_true，默认值为False，帮助信息说明使用自对弈参数含义
    group.add_argument("--selfplay-algorithm", type=str, default='sp', choices=["sp", "fsp", "pfsp"], help="Specifiy the selfplay algorithm (default 'sp')")  # 添加自对弈算法参数，类型为字符串，默认值为'sp'，可选值为["sp", "fsp", "pfsp"]，帮助信息说明自对弈算法参数含义
    group.add_argument('--n-choose-opponents', type=int, default=1, help="number of different opponents chosen for rollout. (default 1)")  # 添加选择对手数量参数，类型为整数，默认值为1，帮助信息说明选择对手数量参数含义
    group.add_argument('--init-elo', type=float, default=1000.0, help="initial ELO for policy performance. (default 1000.0)")  # 添加初始ELO分数参数，类型为浮点数，默认值为1000.0，帮助信息说明初始ELO分数参数含义
    return parser  # 返回配置好的参数解析器对象


def _get_save_config(parser: argparse.ArgumentParser):  # 定义获取保存配置的函数
    """  # 函数文档字符串开始
    Save parameters:  # 保存参数：
        --save-interval <int>  # 保存间隔参数
            time duration between contiunous twice models saving. (default 1)  # 连续两次模型保存之间的时间间隔，默认1
    """  # 函数文档字符串结束
    group = parser.add_argument_group("Save parameters")  # 添加保存参数组
    group.add_argument("--save-interval", type=int, default=1, help="time duration between contiunous twice models saving. (default 1)")  # 添加保存间隔参数，类型为整数，默认值为1，帮助信息说明保存间隔参数含义
    return parser  # 返回配置好的参数解析器对象


def _get_log_config(parser: argparse.ArgumentParser):  # 定义获取日志配置的函数
    """  # 函数文档字符串开始
    Log parameters:  # 日志参数：
        --log-interval <int>  # 日志间隔参数
            time duration between contiunous twice log printing. (default 5)  # 连续两次日志打印之间的时间间隔，默认5
    """  # 函数文档字符串结束
    group = parser.add_argument_group("Log parameters")  # 添加日志参数组
    group.add_argument("--log-interval", type=int, default=5, help="time duration between contiunous twice log printing. (default 5)")  # 添加日志间隔参数，类型为整数，默认值为5，帮助信息说明日志间隔参数含义
    return parser  # 返回配置好的参数解析器对象


def _get_eval_config(parser: argparse.ArgumentParser):  # 定义获取评估配置的函数
    """  # 函数文档字符串开始
    Eval parameters:  # 评估参数：
        --use-eval  # 使用评估参数
            by default, do not start evaluation. If set, start evaluation alongside with training. (default False)  # 默认不启动评估，如果设置则在训练过程中启动评估，默认False
        --n-eval-rollout-threads <int>  # 评估回放缓冲线程数参数
            number of parallel envs for evaluating rollout. by default 1 (default 1)  # 评估回放使用的并行环境数，默认1
        --eval-interval <int>  # 评估间隔参数
            time duration between contiunous twice evaluation progress. (default 25)  # 连续两次评估过程之间的时间间隔，默认25
        --eval-episodes <int>  # 评估片段数参数
            number of episodes of a single evaluation. (default 32)  # 单次评估的片段数，默认32
    """  # 函数文档字符串结束
    group = parser.add_argument_group("Eval parameters")  # 添加评估参数组
    group.add_argument("--use-eval", action='store_true', default=False, help="by default, do not start evaluation. If set, start evaluation alongside with training.")  # 添加使用评估参数，action为store_true，默认值为False，帮助信息说明使用评估参数含义
    group.add_argument("--n-eval-rollout-threads", type=int, default=1, help="Number of parallel envs for evaluating rollout (default 1)")  # 添加评估回放缓冲线程数参数，类型为整数，默认值为1，帮助信息说明评估回放缓冲线程数参数含义
    group.add_argument("--eval-interval", type=int, default=25, help="time duration between contiunous twice evaluation progress. (default 25)")  # 添加评估间隔参数，类型为整数，默认值为25，帮助信息说明评估间隔参数含义
    group.add_argument("--eval-episodes", type=int, default=32, help="number of episodes of a single evaluation. (default 32)")  # 添加评估片段数参数，类型为整数，默认值为32，帮助信息说明评估片段数参数含义
    return parser  # 返回配置好的参数解析器对象

def _get_render_config(parser: argparse.ArgumentParser):  # 定义获取渲染配置的函数
    """  # 函数文档字符串开始
    Render parameters:  # 渲染参数：
        --render-opponent-index <int>  # 渲染对手索引参数
            the index of opponent policy in the opponent pool. by default 0 (default 'latest')  # 对手池中对手策略的索引，默认'latest'
        --render-index <int>  # 渲染索引参数
            the index of opponent policy in the opponent pool. by default 0 (default 'latest')  # 对手池中对手策略的索引，默认'latest'
    """  # 函数文档字符串结束
    group = parser.add_argument_group("Render parameters")  # 添加渲染参数组
    group.add_argument("--render-opponent-index", type=str, default='latest', help="the index of opponent policy in the opponent pool. by default latest")  # 添加渲染对手索引参数，类型为字符串，默认值为'latest'
    group.add_argument("--render-index", type=str, default='latest', help="the index of ego policy. by default latest")  # 添加渲染索引参数，类型为字符串，默认值为'latest'
    return parser  # 返回配置好的参数解析器对象


if __name__ == "__main__":  # 主程序入口条件判断
    parser = get_config()  # 获取配置参数解析器
    all_args = parser.parse_args()  # 解析所有命令行参数
