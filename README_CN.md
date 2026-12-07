# SP-VLA: A Joint Model Scheduling and Token Pruning Approach for VLA Model Acceleration

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2506.12723)
[![Code](https://img.shields.io/badge/Code-GitHub-blue)](https://github.com/ChildTang/SP-VLA#)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

---

## 📖 简介

视觉-语言-动作（Vision-Language-Action, VLA）模型在机器人操作任务中展现出了强大的泛化能力，但其推理过程通常依赖大规模视觉和语言模型，计算开销较高，难以满足实时部署需求。

在实际任务中，我们观察到**动作生成在时间维度上存在明显冗余**：许多连续运动阶段的动作具有稳定趋势，可以基于历史信息快速预测，而只有在关键决策节点（如抓取或放置）时，才需要复杂的视觉-语言推理。

基于这一观察，我们提出 **SP-VLA**，一种面向VLA模型推理加速的框架，通过**模型调度（Model Scheduling）**和**Token裁剪（Token Pruning）**两种机制提升推理效率：

- **模型调度**：根据动作类型动态选择推理路径，在简单运动阶段使用轻量级动作生成器，在关键决策阶段调用完整VLA模型。
- **Token裁剪**：利用空间和语义信息筛选关键视觉token，在保持空间理解能力的同时减少输入规模。

通过结合这两种机制，SP-VLA在保证模型决策能力的同时显著降低推理开销，使VLA模型更适合实际机器人系统部署。

<div align="center">
  <img src="img/image.png" alt="SP-VLA Framework" width="800"/>
</div>

---

## 🚀 主要特性

### 1. 自适应Token剪枝 (Adaptive Token Pruning)
- **基于注意力的剪枝**: 利用SigLIP视觉编码器的注意力分数识别重要的视觉token
- **边缘检测增强**: 结合Canny边缘检测确保保留包含关键边缘信息的token
- **动态剪枝率**: 根据机器人运动速度自适应调整剪枝强度
  - 高速运动时保留更多token以确保精度
  - 低速运动时更激进地剪枝以提升速度

### 2. 步骤跳过 (Step Skipping)
- **运动模式检测**: 识别机器人执行平稳平面运动的场景
- **线性回归预测**: 使用岭回归对历史动作进行拟合，预测下一步动作
- **条件跳过**: 仅在满足以下条件时跳过模型推理：
  - 垂直运动相对于水平运动足够小
  - 绝对垂直位移低于阈值
  - 历史动作缓冲区包含足够的生成动作

---

## 📊 实验结果

### 仿真实验

在 **LIBERO benchmark** 上，SP-VLA 在保持任务成功率不变的情况下实现 **1.5× 推理加速**。  
在 **SimplerEnv** 环境中，SP-VLA 不仅实现 **2.4× 加速**，同时 **任务性能提升 6%**。

<div align="center">
  <img src="img/image-1.png" alt="LIBERO Results" width="800"/>
  <img src="img/image-2.png" alt="SimplerEnv Results" width="800"/>
</div>

### 可视化示例

这些任务覆盖了 **空间推理、长时序操作以及复杂物体交互** 等多种机器人操作场景。

<div align="center">
  <img src="img/image-3.png" alt="Task Visualization" width="800"/>
</div>

### 真实机器人实验

在 **Franka Panda 机械臂** 上进行真实机器人实验，结果表明：

- 实现 **2.5× 端到端推理加速**
- 任务成功率 **仅下降 1%**

<div align="center">
  <img src="img/image-4.png" alt="Real Robot Experiment 1" width="600"/>
  <img src="img/image-5.png" alt="Real Robot Experiment 2" width="600"/>
</div>
---

## 🎯 快速开始

### 1. 安装环境

```bash
# 克隆本仓库
git clone https://github.com/ChildTang/SP-VLA.git
cd SP-VLA

# 按照OpenVLA的安装步骤安装本项目
# 详见: https://github.com/openvla/openvla
```

### 2. 运行评估

```bash
# 在LIBERO Spatial任务上评估
cd experiments/robot/libero
python run_libero.py \
    --pretrained_checkpoint /path/to/checkpoint \
    --task_suite_name libero_spatial \
    --cuda_device 0
```

---

## 📁 项目结构

```
openvla_rule/
├── experiments/
│   └── robot/
│       ├── libero/
│       │   └── run_libero.py          # LIBERO评估脚本
│       ├── openvla_utils.py           # OpenVLA工具函数
│       └── robot_utils.py             # 机器人通用工具
├── prismatic/
│   ├── extern/hf/
│   │   └── modeling_prismatic.py      # 核心模型实现（含优化）
```

---

## 🔧 核心实现

### Token剪枝实现

Token剪枝在 `prismatic/extern/hf/modeling_prismatic.py` 的 `PrismaticVisionBackbone.forward()` 中实现：

```python
# 1. 提取注意力分数
siglip_attn = compute_attention_scores(siglip_q, siglip_k)

# 2. 动态阈值计算
threshold = calculate_dynamic_threshold(z_trans, cfg)

# 3. 选择重要token
important_idx = select_tokens_by_attention(siglip_attn, threshold)

# 4. 结合边缘检测
edge_idx = detect_edge_tokens(raw_image)
important_idx = union(important_idx, edge_idx)

# 5. 应用剪枝
patches = patches[:, important_idx]
```

### 步骤跳过实现

步骤跳过在 `OpenVLAForActionPrediction.predict_action()` 中实现：

```python
# 1. 检查运动模式
if is_planar_movement(recent_actions):
    # 使用线性回归预测
    action = fit_next_action(action_history)
else:
    # 运行完整VLA推理
    action = vla.generate(...)
```

---

## 📝 引用

如果你使用了本代码，请引用我们的论文：

```bibtex
@article{li2025sp,
  title={Sp-vla: A joint model scheduling and token pruning approach for vla model acceleration},
  author={Li, Ye and Meng, Yuan and Sun, Zewen and Ji, Kangye and Tang, Chen and Fan, Jiajun and Ma, Xinzhu and Xia, Shutao and Wang, Zhi and Zhu, Wenwu},
  journal={arXiv preprint arXiv:2506.12723},
  year={2025}
}
```

---

## 🙏 致谢

本项目基于以下优秀工作：
- [OpenVLA](https://github.com/openvla/openvla) - 原始OpenVLA实现
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) - 机器人学习基准

---

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

**注意**: 本实现专注于推理加速。如需训练相关功能，请参考原始OpenVLA仓库。
