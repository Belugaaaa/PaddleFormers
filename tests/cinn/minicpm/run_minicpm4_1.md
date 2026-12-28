# MiniCPM4.1-8B CINN 测试

使用完整官方 `openbmb/MiniCPM4.1-8B` 权重，通过统一的 `minicpm` 组网比较动态图和 CINN。
官方配置保持 `model_type="minicpm"`、`architectures=["MiniCPMForCausalLM"]`，
由 `AutoConfig` / `AutoModelForCausalLM` 正常加载，不再使用 `minicpm4_1` 特殊路由。

## 权重与输入

权重固定版本为 `3a8dfed9c79a45e07dbff95bcd49d792343fa1a3`，
来源为 [MiniCPM4.1-8B](https://huggingface.co/openbmb/MiniCPM4.1-8B/tree/3a8dfed9c79a45e07dbff95bcd49d792343fa1a3)。
保留原始 safetensors、配置和分词器，使用套件原生 `flex_checkpoint` 加载，无需单独转换权重。

将配套权重包解压到模型目录后校验：

```bash
export MODEL_DIR=/path/to/MiniCPM4.1-8B
(cd "$MODEL_DIR" && sha256sum -c weights.sha256)
```

两个脚本复用相同的固定英文文本：
`Weather forecasting uses atmospheric observations and physical models to predict future weather. `，重复 32 次。
推理取前 128 token，训练取前 65 token 并错位构造 64 token 的输入和标签。
运行记录包含实际 token 输入的 SHA256。配套包的 `data/train.txt` 保存完整原始文本。

## 环境与运行

需要支持 CINN 的 Paddle GPU、PaddleFormers 依赖及 CUDA toolkit；`nvcc` 须在 `PATH`。
FP32 测试使用 80 GB GPU；两种模式必须使用同一张 GPU、相同依赖及环境配置。
依赖版本见配套包 `environment.json`。该模型使用统一的 MiniCPM CINN 脚本，原 MiniCPM-1B 默认参数保持不变。

在仓库根目录运行，输出目录必须为新目录：

```bash
export CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0
export FLAGS_use_accuracy_compatible_kernel=1
export FLAGS_new_executor_use_inplace=1
export FLAGS_new_executor_serial_run=1
export FLAGS_allocator_strategy=auto_growth
export FLAGS_cinn_parallel_compile_thread=1
export OMP_NUM_THREADS=4
export RESULT_DIR=outputs/minicpm4_1_cinn

python tests/cinn/minicpm/lora_inference.py \
  --source "$MODEL_DIR" --dtype float32 --length 128 \
  --checkpoint-format flex_checkpoint --attention-backend sdpa --fuse-rms-norm \
  --output "$RESULT_DIR/inference"

export FLAGS_new_executor_use_inplace=0

python tests/cinn/minicpm/lora_training.py \
  --source "$MODEL_DIR" --dtype float32 --length 64 \
  --checkpoint-format flex_checkpoint --attention-backend eager --compile-scope mlp \
  --mode dynamic --steps 1000 --output "$RESULT_DIR/training"

python tests/cinn/minicpm/lora_training.py \
  --source "$MODEL_DIR" --dtype float32 --length 64 \
  --checkpoint-format flex_checkpoint --attention-backend eager --compile-scope mlp \
  --mode cinn --steps 1000 --output "$RESULT_DIR/training"

python tests/cinn/minicpm/compare_lora_results.py "$RESULT_DIR/training" \
  --output "$RESULT_DIR/training/comparison.json"
```

推理使用 `backend="CINN", full_graph=True`，两端同样开启 SDPA 和 fused RMSNorm。
训练复用仓库已有的逐层编译方式：全部 32 层的 MLP forward 分别使用
`backend="CINN", full_graph=True`，并检查每层均生成编译缓存；完整模型执行前向、反向和 LoRA 更新。
attention、embedding、RoPE、norm/head、loss 和优化器在该编译边界外。
训练两端均使用 eager attention、普通 RMSNorm，关闭执行器 inplace。
该设置针对当前环境的训练编译稳定性；不将 MLP 编译记作完整模型整图训练编译。
首次编译与稳态推理计时分开，推理预热 5 次、计时 20 次；训练两端各预热 5 步，再各计时 1000 步。
训练冻结完整基座，使用 q/v LoRA r8、alpha16，Adam 学习率 `1e-5`，batch=1、seed=42。

`comparison.json` 分别报告数值检查与吞吐提升，包含第 401—500 步平均 loss。
逐步 loss 和耗时保存在 CSV；初始参数、首步梯度采样保存在诊断文件中。
这是固定输入的编译器数值与性能测试，模型任务精度材料由对应模型 PR 提供。
