# KohakuMossTrainer 调查 · 2026-10-27

## 范围与结论

只调查公开文档、配置和源码，并对照本项目的 MOSS 接口；未安装依赖、未运行 GPU 训练、未改训练功能，也未发布更新。适合作为 MOSS 可选实验引擎进行后续对比；当前证据不足以替换 Fizgig 或宣称更快、角色更像。

调查固定到 GitHub API 回读的 main 提交 `da5dd97e15492e4dfb3caa171f023388004884ff`。提交时间 `2026-10-20T18:30:30Z`（北京时间 2026-10-21 02:30:30）。原始树和提交记录保存在 `work/kohakumoss-research-20261027/`。下列源地址均固定提交，避免默认分支变化。

## 能力与可用价值

- 面向 MOSS-Image，有 LoRA/LoCon、LoHa、LoKr、DoRA、DyLoRA、GLoRA、OFT、BOFT 和全量微调；采用令牌打包、多种缓存、checkpoint/offload 策略。[1]
- Windows 原生安装流程、单 GPU 训练可用；Windows 文档推荐 Python 3.12 和 CUDA PyTorch，对可选 Triton/TileLang 提供降级路径。多 GPU 训练仅 Linux。硬件表列 NVIDIA 和 Intel XPU，未列 AMD 的已验证支持；不能用它承诺解决 A 卡安装问题。[1][2]
- 独立 8GB / 6GB 配置：8GB 用 minimal、分块搬运、激活/梯度卸载、主存优化器状态；6GB 强制离线 latent 与文本缓存，CPU AdamW。[3][4]
- 8GB 配置文档列训练阶段约 19 GiB 主存，开启默认预览时构建峰值约 32 GiB；预览关闭且双离线缓存可以避免加载文本编码器。显存节省不能等同于低内存需求。[1]
- 可导出 ComfyUI safetensors，处理 fused QKV；训练 checkpoint 的 trainable.safetensors 和导出的 Comfy 文件用途不同。应使用正式导出流程并在实际 ComfyUI MOSS loader 上验收。[5]

## 重要限制

### 显存测量与速度

README 低显存表列 5090、4090、3090、2080 Ti、Tesla T10；6GB / 8GB 行是限显存配置测试，不是本机 RTX 4070 Laptop 或用户 RTX 3060 Laptop 的实测。5090 的 8GB cap、双缓存约 0.98 samples/s 是特定 token packing/缓存设置的样本吞吐，不能直接换算为我们的固定 batch step/s。需要在同卡、同数据、相同分辨率/训练令牌预算、rank、缓存条件下对照，区分预热、缓存、训练、采样、主存峰值和结果质量。[1]

### 遮罩尚未形成端到端支持

训练文档明确写 `masked_mse` 虽在 registry 里存在，但因数据源不产生 loss mask 而被校验拒绝。因此不能把底层损失函数带 mask 参数理解为用户可以导入遮罩训练。[6][7]

### 多角色接入需要适配

我们当前的角色配置、单人/合照/左右互换验证提示、MOSS bbox JSON，以及 DOP 设置由 `kohya_core/moss_multi_character.py` 和 `kohya_core/fizgig_adapter.py` 协调。上游的通用图片/文字数据训练能力不能自动证明兼容我们的多人模式。接入时应独立实现参数、数据、日志进度、停止/确认交接、续训状态、采样和导出接口，避免共用 Fizgig 环境或把不支持的遮罩开关显示为可用。

### 许可证

KohakuMoss License 1.0 是以 Apache 2.0 加额外命名要求的许可证。第 10 条涉及衍生项目名称以及训练产物元数据/模型卡署名。整合与分发前需要按原文逐项核对，不能按本项目的 MIT 许可证概括该引擎。[8]

## 建议的下一步（尚未执行）

1. 隔离环境复用现有模型，对比本机 8GB 的 512、1024 单角色普通 LoRA，先验证停启、续训、采样和 ComfyUI 导出。
2. 记录每阶段时间、显存与系统内存峰值；使用相同提示词/seed 对比相似度与过拟合。
3. 验证双角色触发词、正反站位及原有标注数据转换；不能用单人成功代替多人验收。
4. 再决定是否添加“训练引擎：Fizgig / KohakuMoss（实验）”；遮罩功能在上游数据链路未完成前保持明确不可用。

## 一手来源

[1] https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/da5dd97e15492e4dfb3caa171f023388004884ff/README.md
[2] https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/da5dd97e15492e4dfb3caa171f023388004884ff/docs/guides/install-windows.md
[3] https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/da5dd97e15492e4dfb3caa171f023388004884ff/configs/moss/vram/vram_8g.py
[4] https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/da5dd97e15492e4dfb3caa171f023388004884ff/configs/moss/vram/vram_6g.py
[5] https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/da5dd97e15492e4dfb3caa171f023388004884ff/docs/guides/export-to-comfy.md
[6] https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/da5dd97e15492e4dfb3caa171f023388004884ff/docs/concepts/training.md
[7] https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/da5dd97e15492e4dfb3caa171f023388004884ff/src/kohakumoss/diffusion/objective/loss.py
[8] https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/da5dd97e15492e4dfb3caa171f023388004884ff/LICENSE
