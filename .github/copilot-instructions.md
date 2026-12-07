
# VLA Research Development Instructions

## 1. Research Context

This project is used for research on efficient Vision-Language-Action (VLA) models.

Main research topics:
- Structured pruning
- Visual token pruning
- Attention pruning
- Model quantization
- Inference acceleration
- Temporal redundancy reduction
- Spatial redundancy reduction

Main projects:
- SP-VLA
- OpenVLA
- LIBERO
- MuJoCo

Development environment:
- Windows 11 + WSL2
- Ubuntu 22.04
- Conda environment: spvla
- GPU: NVIDIA RTX 4060 Laptop, 8GB VRAM
- PyTorch: 2.2.0+cu121
- CUDA: 12.1
- Project root: ~/EmbodiedAI/projects/

## 2. Environment Protection

- Always use the existing spvla Conda environment.
- Do not upgrade or reinstall PyTorch, CUDA, NumPy or other dependencies without explicit approval.
- Do not modify system CUDA configurations.
- Do not execute sudo or apt installation commands without approval.
- Do not delete model weights, datasets, checkpoints or experiment results.
- Do not download large models or datasets without approval.
- Do not start full training or long-running LIBERO evaluations without approval.
- Verify Python interpreter and GPU availability before running experiments.

## 3. Code Modification Rules

- Inspect the existing implementation before modifying code.
- Understand the complete model inference pipeline first.
- Identify the exact files and functions responsible for each operation.
- Preserve the original model implementation whenever possible.
- Implement new research methods in separate modules.
- Avoid unnecessary refactoring.
- Do not silently change model architecture or inference behavior.
- Keep changes small, modular and reproducible.

## 4. Research Methodology

When implementing pruning or acceleration methods:

1. Establish the original model baseline.
2. Identify computational and memory bottlenecks.
3. Explain the theoretical motivation.
4. Define the proposed algorithm.
5. Implement the method with minimal changes.
6. Verify correctness.
7. Evaluate task performance and inference efficiency.
8. Compare against the original baseline.

For experiments, record:
- Random seed
- Model checkpoint
- Dataset and task
- Input resolution and token count
- Precision and data type
- GPU and software environment
- Inference latency
- Peak GPU memory
- Task success rate

For GPU timing:
- Include warm-up iterations.
- Use torch.cuda.synchronize() around GPU timing.
- Report repeated measurements.
- Separate preprocessing, model inference and action postprocessing latency when possible.
- Report median and percentile latency where appropriate.

## 5. Testing Rules

- Start with static inspection and lightweight tests.
- Test individual modules before full model evaluation.
- Prefer a single-task or small-scale evaluation before a full benchmark.
- Do not claim an experiment passed unless it was actually executed.
- Do not fabricate experimental results.
- Report errors and limitations honestly.

## 6. Agent Behavior

Before modifying code:
- Explain the implementation plan.
- List the files that need to change.
- Identify potential compatibility issues.
- Estimate computational requirements.

After modifying code:
- Summarize all changed files.
- Explain the algorithmic changes.
- Provide exact commands to reproduce the test.
- Report actual test results.
- Show important limitations.

Always preserve the user's control over environment changes, model downloads, long-running experiments and Git commits.
