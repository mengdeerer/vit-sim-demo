# Qwen2.5-VL Patch Similarity Demo

一个基于 `Qwen/Qwen2.5-VL-3B-Instruct` 的图片 patch 相似度可视化工具。

上传一张图片后，程序会提取视觉编码器输出的 patch embedding，计算任意
patch 与整张图所有 patch 的 cosine similarity，并以热力图形式叠加显示。

## 功能特性

- 上传单张图片并自动完成视觉特征提取
- 基于 Qwen2.5-VL visual encoder 计算 patch embedding
- 点击图片任意位置，查看该 patch 对全图的相似度分布
- 展示 patch 网格、热力图以及最相似 patch 统计信息
- 兼容较新的 `transformers` 字段命名变更

## 运行效果

界面包含三个主要区域：

- 图片上传区
- patch 网格预览区
- 相似度热力图区与统计信息区

交互流程：

1. 启动 Gradio 应用
2. 上传一张图片
3. 等待模型完成首次加载与 embedding 提取
4. 点击网格图上的任意位置
5. 查看该位置 patch 对整张图的相似度热力图与 Top-K 统计

## 环境要求

- Python `>= 3.12`
- 建议使用 `uv`
- 首次运行需要下载 Hugging Face 模型权重
- 支持 `MPS` 的 macOS 设备会优先使用 `MPS`，否则退回 `CPU`

## 安装依赖

```bash
uv sync
```

如果你只想直接运行，也可以：

```bash
uv run app.py
```

## 启动方式

```bash
uv run app.py
```

启动成功后，默认访问地址通常为：

```text
http://127.0.0.1:7860
```

## 项目结构

```text
.
├── app.py           # Gradio 主程序
├── main.py          # 最小入口示例
├── pyproject.toml   # 项目依赖声明
└── uv.lock          # 锁定依赖版本
```

## 实现说明

程序核心流程如下：

1. 使用 `AutoProcessor` 对输入图片进行 resize 与张量化
2. 调用 `Qwen2.5-VL` 的 visual encoder 提取 patch embedding
3. 对 embedding 做 L2 normalize
4. 计算所有 patch 两两之间的 cosine similarity
5. 将选中 patch 的相似度结果映射回二维网格
6. 生成热力图并叠加到处理后的图片上

## 已知限制

- 首次启动会下载并加载较大的模型，耗时明显
- 当前仅支持单张图片分析
- 大分辨率图片虽然会被限制像素数，但首次推理仍可能较慢
- 热力图基于模型 resize 后的图像网格，不是原图逐像素语义分割

## 常见问题

### 1. 首次运行很慢

这是正常现象。首次运行需要下载模型权重并初始化视觉编码器。

### 2. 为什么图片会被缩放

Qwen2.5-VL 的视觉输入要求尺寸满足特定约束，程序会先做 resize，再在
resize 后的图像网格上进行相似度计算。

### 3. 为什么不是整图语义分割

这个项目展示的是视觉 token / patch 级别的 embedding 相似度，而不是语义
分割模型输出。

## 后续可扩展方向

- 支持保存热力图结果
- 支持批量图片对比
- 支持切换不同 colormap
- 支持显示 patch 索引与坐标提示
- 支持导出选中 patch 的相似度矩阵
