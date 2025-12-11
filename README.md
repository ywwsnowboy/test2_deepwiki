# 空战机动决策

## 1 介绍

轻型飞机游戏：一个轻量级、可扩展、封装了Gym接口的飞机竞技环境，包含基准强化学习算法

我们提供了一个红蓝飞机对抗的竞技环境，包括单机控制、1v1对抗和2v2对抗设置。飞行动力学基于JSBSIM，导弹动力学基于我们实现的比例导引。我们还提供了用于自博弈或对抗基准训练的ppo和mappo算法实现。

## 2 代码仿真进度

### 20251201

能够仿真运行`scripts/train_selfplay_shoot_txt.py`文件进行训练。

### 2025120211

运行`scripts/train_selfplay_shoot_txt.py`模型进行训练，`scripts/train_selfplay_shoot_txt.py`为1v1携带导弹进行作战的仿真训练模型。

```python
python scripts/train_selfplay_shoot_txt.py
```

训练完成后，会在`E:\GitSync\AirCombat\results\SingleCombat\1v1\ShootMissile\HierarchySelfplay\ppo\v1\`文件夹下生成`run*`文件夹，在`run*`文件夹下会生成各种 pt 文件：`actor_0.pt  actor_1.pt  actor_2.pt  actor_3.pt  actor_4.pt  actor_5.pt  actor_latest.pt  critic_latest.pt`

在终端中运行`scripts/render_selfplay_shoot_txt.py`可在`E:\GitSync\AirCombat\results`文件夹中生成 `v1.txt.acmi` 文件

```python
python scripts/render_selfplay_shoot_txt.py --model-dir E:\GitSync\AirCombat\results\SingleCombat\1v1\ShootMissile\HierarchySelfplay\ppo\v1\run9
```

将 `v1.txt.acmi` 文件导入到 `Tacview` 可实现作战过程的可视化。
