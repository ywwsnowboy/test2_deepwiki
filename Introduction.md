

# 空战机动决策

## 1 原始介绍

Light Aircraft Game: A lightweight, scalable, gym-wrapped aircraft competitive environment with baseline reinforcement learning algorithms

轻型飞机游戏：一个轻量级、可扩展、封装了Gym接口的飞机竞技环境，包含基准强化学习算法

We provide a competitive environment for red and blue aircrafts games, which includes single control setting, 1v1 setting and 2v2 setting. The flight dynamics based on JSBSIM, and missile dynamics based on our implementation of proportional guidance. We also provide ppo and mappo implementation for self-play or vs-baseline training.
我们提供了一个红蓝飞机对抗的竞技环境，包括单机控制、1v1对抗和2v2对抗设置。飞行动力学基于JSBSIM，导弹动力学基于我们实现的比例导引。我们还提供了用于自博弈或对抗基准训练的ppo和mappo算法实现。

![fromework](assets/framework.jpg)

### 1.1 安装

```shell
# create python env
# 创建python环境
conda create -n jsbsim python=3.8
# install dependency
# 安装依赖
pip install torch pymap3d jsbsim==1.1.6 geographiclib gym==0.20.0 wandb icecream setproctitle. 

- Download Shapely‑1.7.1‑cp38‑cp38‑win_amd64.whl from [here](https://www.lfd.uci.edu/~gohlke/pythonlibs/#shapely), and `pip install shaply` from local file.
- 从 [此处](https://www.lfd.uci.edu/~gohlke/pythonlibs/#shapely) 下载 Shapely‑1.7.1‑cp38‑cp38‑win_amd64.whl，并从本地文件运行 `pip install shaply` 进行安装。

- Initialize submodules(*JSBSim-Team/jsbsim*): `git submodule init; git submodule update`
- 初始化子模块(*JSBSim-Team/jsbsim*): `git submodule init; git submodule update`
```
### 1.2 环境

We provide all task configs in  `envs/JSBSim/configs`, each config corresponds to a task.
我们在 `envs/JSBSim/configs` 中提供了所有任务配置，每个配置文件对应一个任务。

#### 1.2.1 SingleControl 单机控制

SingleControl env includes single agent heading task, whose goal is to train agent fly according to the given direction, altitude and velocity. The trained agent can be used to design baselines or become the low level policy of the following combat tasks. We can designed two baselines, as shown in the video:
单机控制环境包含单智能体航向任务，其目标是训练智能体按照给定的方向、高度和速度飞行。训练好的智能体可用于设计基准，或作为后续战斗任务的底层策略。我们设计了两个基准，如视频所示：

![singlecontrol](assets/1_control.gif)

The red is manever_agent, flying in a triangular trajectory. The blue is pursue agent, constantly tracking the red agent. You can reproduce this by `python envs/JSBSim/test/test_baseline_use_env.py`.
红色的是机动智能体，按三角形轨迹飞行。蓝色的是追踪智能体，持续追踪红色智能体。你可以通过运行 `python envs/JSBSim/test/test_baseline_use_env.py` 来复现这一过程。

#### 1.2.2 SingleCombat 单机对抗

SingleCombat env is for two agents 1v1 competitive tasks, including NoWeapon tasks and Missile tasks. We provide self-play setting and vs-baseline setting for each task. Due to the fact that learning to fly and combat simultaneously is non-trival, we also provide a hierarchical framework, where the upper level control gives the direction, altitude and velocity, the low level control use the model trained in SingleControl.
单机对抗环境用于两个智能体的1v1竞技任务，包括无武器任务和导弹任务。我们为每个任务提供了自博弈设置和对抗基准设置。由于同时学习飞行和战斗并非易事，我们还提供了一个分层框架，其中上层控制给出方向、高度和速度，下层控制使用在单机控制中训练好的模型。


- NoWeapon tasks require the agent to be in an posture advantage, which means the agent need to fly towards the tail of its opponent and maintain a proper distance.
- 无武器任务要求智能体处于姿态优势，这意味着智能体需要飞向对手的尾部并保持适当的距离。
- Missile tasks require the agent learn to shoot down oppoents and dodge missiles. Missile engines are based on proportional guidance, we provide a document for our impletation [here](docs/missile_engine). We can futher divide missile tasks into into two categories:
- 导弹任务要求智能体学习击落对手并躲避导弹。导弹引擎基于比例导引，我们在 [此处](docs/missile_engine) 提供了实现文档。我们可以将导弹任务进一步分为两类：
  - Dodge missile task. Missile launches are controled by rules, train agent learn to dodge missile.
  - 躲避导弹任务。导弹发射由规则控制，训练智能体学习躲避导弹。
  - Shoot missile task. Missile launches are also learning goals. But training from scratch to learn launching missiles is not trival, we need to introduce some prior knowledge for policy learning. We use property that conjugate prior of binomial distribution is beta distribution to address this issue, refer to [here](docs/parameterized_shooting.md) for more details.  A demo for shoot missile task:
  - 发射导弹任务。导弹发射也是学习目标。但从零开始学习发射导弹并非易事，我们需要为策略学习引入一些先验知识。我们利用二项分布的共轭先验是Beta分布这一性质来解决这个问题，详情请参考 [此处](docs/parameterized_shooting.md)。发射导弹任务演示：

![1v1_missile](assets/1v1_missile.gif)

#### 1.2.3 MultiCombat 多机对抗

MultiCombat env is for four agents 2v2 competitive tasks. The setting is same as SingleCombat. A demo for non-weapon tasks:
多机对抗环境用于四个智能体的2v2竞技任务。设置与单机对抗相同。无武器任务演示：

![2v2_posture](assets/2v2_posture.gif)

### 1.3 Quick Start 快速开始

#### 1.3.1 Training 训练

```bash
cd scripts
bash train_*.sh
```
We have provide scripts for five tasks in `scripts/`.
我们在 `scripts/` 中提供了五个任务的脚本。

- `train_heading.sh` is for SingleControl environment heading task.
- `train_heading.sh` 用于单机控制环境航向任务。
- `train_vsbaseline.sh` is for SingleCombat vs-baseline tasks.
- `train_vsbaseline.sh` 用于单机对抗环境对抗基准任务。
- `train_selfplay.sh` is for SingleCombat self-play tasks.
- `train_selfplay.sh` 用于单机对抗环境自博弈任务。
- `train_selfplay_shoot.sh` is for SingleCombat self-play shoot missile tasks.
- `train_selfplay_shoot.sh` 用于单机对抗环境自博弈发射导弹任务。
- `train_share_selfplay.sh` is for MultipleCombat self-play tasks.
- `train_share_selfplay.sh` 用于多机对抗环境自博弈任务。

It can be adapted to other tasks by modifying a few parameter settings.
通过修改少量参数设置，可以适配其他任务。

- `--env-name` includes options ['SingleControl', 'SingleCombat', 'MultipleCombat'].
- `--env-name` 包括选项 ['SingleControl', 'SingleCombat', 'MultipleCombat']。
- `--scenario` corresponds to yaml file in `envs/JBSim/configs` one by one.
- `--scenario` 一一对应 `envs/JBSim/configs` 中的yaml文件。
- `--algorithm` includes options [ppo, mappo], ppo for SingleControl and SingleCombat, mappo for MultipleCombat
- `--algorithm` 包括选项 [ppo, mappo]，ppo用于单机控制和单机对抗，mappo用于多机对抗。

The description of parameter setting refers to `config.py`.
参数设置说明请参考 `config.py`。
Note that we set parameters `--use-selfplay --selfplay-algorithm --n-choose-opponents --use-eval --n-eval-rollout-threads --eval-interval --eval-episodes` in selfplay-setting training. `--use-prior` is only set true for shoot missile tasks.
注意，在自博弈设置训练中，我们设置了参数 `--use-selfplay --selfplay-algorithm --n-choose-opponents --use-eval --n-eval-rollout-threads --eval-interval --eval-episodes`。`--use-prior` 仅在发射导弹任务中设置为true。
We use wandb to track the training process. If you set `--use-wandb`, please replace the `--wandb-name` with your name.
我们使用wandb跟踪训练过程。如果你设置了 `--use-wandb`，请将 `--wandb-name` 替换为你的名字。

#### 1.3.2 Evaluate and Render 评估与渲染

```bash
cd renders
python render*.py
```
This will generate a `*.acmi` file. We can use [**TacView**](https://www.tacview.net/), a universal flight analysis tool, to open the file and watch the render videos.
这将生成一个 `*.acmi` 文件。我们可以使用 [**TacView**](https://www.tacview.net/)（一种通用的飞行分析工具）打开该文件并观看渲染视频。

#### 1.3.3 Real-time Telemetry Rendering during Training 训练过程中的实时遥测渲染

We have added support for real-time telemetry rendering using **Tacview Advanced**. This feature allows you to visualize the training process dynamically, providing a clearer understanding of the simulation data and agent behaviors.
我们添加了使用 **Tacview Advanced** 进行实时遥测渲染的支持。此功能允许你动态可视化训练过程，从而更清晰地了解仿真数据和智能体行为。

#### 1.3.4 How to Enable Real-time Rendering 如何启用实时渲染

**Note:** This feature is exclusively available with **Tacview Advanced**, as only the Advanced version supports real-time telemetry.
**注意：** 此功能仅适用于 **Tacview Advanced**，因为只有高级版本支持实时遥测。

1. **Set `real_time`、`--use-eval` and `--eval-interval` Parameters**:
1. **设置 `real_time`、`--use-eval` 和 `--eval-interval` 参数**：
   To enable real-time rendering, include the parameter `--render-mode real_time` in the training script command. 
   要启用实时渲染，请在训练脚本命令中包含参数 `--render-mode real_time`。
   Real-time rendering occurs during the evaluation process. Enable evaluation mode by setting the parameter `--use-eval`. Use `--eval-interval` to control how often evaluation and visualization are performed. For example:
   实时渲染发生在评估过程中。通过设置参数 `--use-eval` 启用评估模式。使用 `--eval-interval` 控制评估和可视化的执行频率。例如：
   ```bash
   bash train_selfplay.sh --render-mode real_time --use-eval --eval-interval 32
   ```
   **Caution:** Real-time visualization may impact performance. Choose an appropriate `--eval-interval` value (e.g., `1` for every episode, `10` for every 10 episodes) based on your system capabilities.
   **注意：** 实时可视化可能会影响性能。根据你的系统能力选择合适的 `--eval-interval` 值（例如，每1个回合设为 `1`，每10个回合设为 `10`）。

2. **Configure Tacview**:
2. **配置 Tacview**：
   - Ensure you have **Tacview Advanced** installed.
   - 确保你已安装 **Tacview Advanced**。
   - In Tacview, go to **Record -> Real-time Telemetry**, and input the IP address and port displayed in the training console output (e.g., `192.168.1.120:12345`).
   - 在 Tacview 中，转到 **Record -> Real-time Telemetry**，并输入训练控制台输出中显示的IP地址和端口（例如 `192.168.1.120:12345`）。

#### 1.3.5 Notes 说明

- **Tacview Requirement**: This feature requires Tacview Advanced to be installed and properly configured.
- **Tacview 要求**：此功能需要安装并正确配置 Tacview Advanced。
- **Optional Use**: If `--render-mode` is not set to `real_time`, the training process will proceed without real-time rendering.
- **可选使用**：如果 `--render-mode` 未设置为 `real_time`，训练过程将在没有实时渲染的情况下进行。
- **Evaluation-based Rendering**: Real-time rendering is tied to the evaluation process and controlled by `--eval-interval`.
- **基于评估的渲染**：实时渲染与评估过程绑定，并由 `--eval-interval` 控制。
- **Non-blocking**: Real-time rendering will not interfere with the training process. It is designed to work seamlessly alongside the existing pipeline.
- **非阻塞**：实时渲染不会干扰训练过程。它旨在与现有流程无缝协同工作。

This functionality enhances training visualization, making it easier to debug and analyze the agent's performance during the simulation.
此功能增强了训练可视化，使得在仿真过程中调试和分析智能体性能变得更加容易。

### 1.4 Citing 引用

If you find this repo useful, pleased use the following citation:
如果你觉得这个仓库有用，请使用以下引用：

````
@misc{liu2022light,
  author = {Qihan Liu and Yuhua Jiang and Xiaoteng Ma},
  title = {Light Aircraft Game: A lightweight, scalable, gym-wrapped aircraft competitive environment with baseline reinforcement learning algorithms},
  year = {2022},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/liuqh16/CloseAirCombat}},
}
````
