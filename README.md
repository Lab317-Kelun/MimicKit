# MimicKit

<p align="center">
  <img src="images/teaser_humanoid.gif" width="32%" style="margin-right: 1px;">
  <img src="images/teaser_g1.gif" width="32%" style="margin-right: 1px;">
  <img src="images/teaser_go2.gif" width="32%">
</p>

该框架提供了一整套用于训练动作控制器的动作模仿方法。代码库追求干净、轻量，并尽量减少依赖。关于 MimicKit 的更详细介绍可参考[入门指南](https://arxiv.org/abs/2510.13794)。当前实现涵盖：
- [DeepMimic](https://xbpeng.github.io/projects/DeepMimic/index.html)
- [AMP](https://xbpeng.github.io/projects/AMP/index.html)
- [ASE](https://xbpeng.github.io/projects/ASE/index.html)
- [ADD](https://xbpeng.github.io/projects/ADD/index.html)

同时包含以下强化学习算法：
- [PPO](https://arxiv.org/abs/1707.06347)
- [AWR](https://xbpeng.github.io/projects/AWR/index.html)

---

## 安装

安装 IsaacGym： https://developer.nvidia.com/isaac-gym

安装依赖：
```
pip install -r requirements.txt
```
从[这里](https://1sfu-my.sharepoint.com/:u:/g/personal/xbpeng_sfu_ca/EclKq9pwdOBAl-17SogfMW0Bved4sodZBQ_5eZCiz9O--w?e=bqXBaa)下载资源与动作数据，并解压至 `data/`。

---

## 训练

训练模型示例命令：
```
python mimickit/run.py --mode train --num_envs 4096 --env_config data/envs/deepmimic_humanoid_env.yaml --agent_config data/agents/deepmimic_humanoid_ppo_agent.yaml --visualize true --log_file output/log.txt --out_model_file output/model.pt
```
- `--mode`：选择 `train` 或 `test`。
- `--num_envs`：并行仿真环境数量。
- `--env_config`：环境配置文件。
- `--agent_config`：智能体配置文件。
- `--visualize`：是否开启可视化。为加速训练，建议关闭渲染。
- `--log_file`：记录训练统计的输出日志。
- `--out_model_file`：保存模型参数的输出文件。
- `--logger`：训练统计记录器，可选 TensorBoard `tb` 或 `wandb`。

也可以通过 `arg_file` 加载参数而非逐项传入命令行：
```
python mimickit/run.py --arg_file args/deepmimic_humanoid_ppo_args.txt --visualize true
```
`arg_file` 中的参数与命令行参数完全等价。所有算法的参数文件位于 `args/`。

---

## 测试

测试模型示例命令：
```
python mimickit/run.py --arg_file args/deepmimic_humanoid_ppo_args.txt --num_envs 4 --visualize true --mode test --model_file data/models/deepmimic_humanoid_spinkick_model.pt
```
- `--model_file`：包含已训练模型参数的 `.pt` 文件。`data/models/` 提供预训练模型，对应训练日志位于 `data/logs/`。

---

## 分布式训练

在多 CPU 或多 GPU 上进行分布式训练：
```
python mimickit/run.py --arg_file args/deepmimic_humanoid_ppo_args.txt --num_workers 2 --device cuda:0
```
- `--num_workers`：并行训练的工作进程数。
- `--device`：训练所用设备，可为 `cpu` 或 `cuda:0`。多 GPU 训练时，工作进程数应不超过可用 GPU 数量。

---

## 训练日志可视化

训练期间若使用 TensorBoard 记录器，会在日志目录生成 TensorBoard `events` 文件，可通过以下命令查看：
```
tensorboard --logdir=output/ --port=6006 --samples_per_plugin scalars=999999
```
输出的 `.txt` 日志亦可使用脚本 `tools/plot_log/plot_log.py` 绘制。

---

## 动作数据

动作数据位于 `data/motions/`。环境配置文件中的 `motion_file` 字段可指定参考动作片段。除了模仿单个片段，也可以指定 `data/datasets/` 中的数据集文件，从而训练一个模仿多段动作的数据集。

`view_motion` 环境可用于可视化动作片段：
```
python mimickit/run.py --mode test --arg_file args/view_motion_humanoid_args.txt --visualize true
```
动作片段由 `mimickit/anim/motion.py` 中的 `Motion` 类表示，并存储在 `.pkl` 文件。每一帧描述角色姿态：
```
[root position (3D), root rotation (3D), joint rotations]
```
其中 3D 旋转使用三维指数映射表示。关节旋转按照 `.xml` 文件（即运动学树的深度优先遍历）中的关节顺序记录。例如在 `data/assets/humanoid/humanoid.xml` 中，每帧包含：
```
[root position (3D), root rotation (3D), abdomen (3D), neck (3D), right_shoulder (3D), right_elbow (1D), left_shoulder (3D), left_elbow (1D), right_hip (3D), right_knee (1D), right_ankle (3D), left_hip (3D), left_knee (1D), left_ankle (3D)]
```
3D 关节使用三维指数映射，1D 关节使用单维旋转角度。

---

## 动作重定向

可以使用 [GMR](https://github.com/YanjieZe/GMR) 执行动作重定向，`tools/gmr_to_mimickit/` 提供将 GMR 文件转换为 MimicKit 格式的脚本。

---

## 引用

如果本代码库对你有所帮助，请引用：
```
@misc{
      MimicKitPeng2025,
      title={MimicKit: A Reinforcement Learning Framework for Motion Imitation and Control}, 
      author={Xue Bin Peng},
      year={2025},
      eprint={2510.13794},
      archivePrefix={arXiv},
      primaryClass={cs.GR},
      url={https://arxiv.org/abs/2510.13794}, 
}
```
也欢迎引用相关论文：
```
@article{
	2018-TOG-deepMimic,
	author = {Peng, Xue Bin and Abbeel, Pieter and Levine, Sergey and van de Panne, Michiel},
	title = {DeepMimic: Example-guided Deep Reinforcement Learning of Physics-based Character Skills},
	journal = {ACM Trans. Graph.},
	issue_date = {August 2018},
	volume = {37},
	number = {4},
	month = jul,
	year = {2018},
	issn = {0730-0301},
	pages = {143:1--143:14},
	articleno = {143},
	numpages = {14},
	url = {http://doi.acm.org/10.1145/3197517.3201311},
	doi = {10.1145/3197517.3201311},
	acmid = {3201311},
	publisher = {ACM},
	address = {New York, NY, USA},
	keywords = {motion control, physics-based character animation, reinforcement learning},
}

@article{
	AWRPeng19,
	author = {Xue Bin Peng and Aviral Kumar and Grace Zhang and Sergey Levine},
	title = {Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning},
	journal = {CoRR},
	volume = {abs/1910.00177},
	year = {2019},
	url = {https://arxiv.org/abs/1910.00177},
	archivePrefix = {arXiv},
	eprint = {1910.00177},
	timestamp = {Tue, 01 October 2019 11:27:50 +0200},
	bibsource = {dblp computer science bibliography, https://dblp.org}
}

@article{
	2021-TOG-AMP,
	author = {Peng, Xue Bin and Ma, Ze and Abbeel, Pieter and Levine, Sergey and Kanazawa, Angjoo},
	title = {AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control},
	journal = {ACM Trans. Graph.},
	issue_date = {August 2021},
	volume = {40},
	number = {4},
	month = jul,
	year = {2021},
	articleno = {1},
	numpages = {15},
	url = {http://doi.acm.org/10.1145/3450626.3459670},
	doi = {10.1145/3450626.3459670},
	publisher = {ACM},
	address = {New York, NY, USA},
	keywords = {motion control, physics-based character animation, reinforcement learning},
}

@article{
	2022-TOG-ASE,
	author = {Peng, Xue Bin and Guo, Yunrong and Halper, Lina and Levine, Sergey and Fidler, Sanja},
	title = {ASE: Large-scale Reusable Adversarial Skill Embeddings for Physically Simulated Characters},
	journal = {ACM Trans. Graph.},
	issue_date = {August 2022},
	volume = {41},
	number = {4},
	month = jul,
	year = {2022},
	articleno = {94},
	publisher = {ACM},
	address = {New York, NY, USA},
	keywords = {motion control, physics-based character animation, reinforcement learning}
}

@inproceedings{
	xu2025parc,
	author = {Xu, Michael and Shi, Yi and Yin, KangKang and Peng, Xue Bin},
	title = {PARC: Physics-based Augmentation with Reinforcement Learning for Character Controllers},
	year = {2025},
	isbn = {9798400715402},
	publisher = {Association for Computing Machinery},
	address = {New York, NY, USA},
	url = {https://doi.org/10.1145/3721238.3730616},
	doi = {10.1145/3721238.3730616},
	booktitle = {Proceedings of the Special Interest Group on Computer Graphics and Interactive Techniques Conference Conference Papers},
	articleno = {131},
	numpages = {11},
	series = {SIGGRAPH Conference Papers '25}
}

@inproceedings{
	zhang2025ADD,
    author={Zhang, Ziyu and Bashkirov, Sergey and Yang, Dun and Shi, Yi and Taylor, Michael and Peng, Xue Bin},
    title = {Physics-Based Motion Imitation with Adversarial Differential Discriminators},
    year = {2025},
    booktitle = {SIGGRAPH Asia 2025 Conference Papers (SIGGRAPH Asia '25 Conference Papers)}
}
```
