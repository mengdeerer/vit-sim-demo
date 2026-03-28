"""
Qwen2.5-VL Image Patch Cosine Similarity 可视化工具

上传图片后，点击图片上的任意位置，查看该 patch 与其他所有 patch 的 cosine similarity 热力图。

依赖安装: pip install -r requirements.txt
运行: python app.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import gradio as gr
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


# ──────────────────────────── 全局状态 ────────────────────────────

class ModelState:
    """模型和当前图片分析的状态容器"""
    def __init__(self):
        self.model = None
        self.processor = None
        self.device = None
        # 当前图片的分析结果
        self.resized_image = None   # 处理后的 PIL 图片
        self.grid_h = 0             # merger 后网格行数
        self.grid_w = 0             # merger 后网格列数
        self.sim_matrix = None      # (N, N) cosine similarity 矩阵
        self.cell_h = 0             # 每个 token 覆盖的像素高度
        self.cell_w = 0             # 每个 token 覆盖的像素宽度

state = ModelState()


# ──────────────────────────── 模型加载 ────────────────────────────

def _get_image_grid_thw(image_inputs):
    """兼容新旧 transformers 字段名，返回视觉网格尺寸张量"""
    for key in ("image_grid_thw", "grid_thw"):
        grid_thw = image_inputs.get(key)
        if grid_thw is not None:
            return grid_thw
    raise KeyError(
        "未在 image_processor 输出中找到 image_grid_thw/grid_thw，"
        f"可用字段: {sorted(image_inputs.keys())}"
    )

def load_model():
    """加载 Qwen2.5-VL-3B-Instruct 模型（仅首次调用时加载）"""
    if state.model is not None:
        return f"模型已就绪 ({state.device})"

    state.device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"

    # 限制图片分辨率，避免 patch 数量爆炸导致 OOM
    # max_pixels=512*28*28 ≈ 401K px → 约 512 个 token
    state.processor = AutoProcessor.from_pretrained(
        model_id,
        use_fast=False,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )

    # 加载完整模型后只保留 visual encoder，节省内存
    full_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.float16,
    )
    # 提取 visual encoder 并移到设备，释放语言模型的内存
    import copy, gc
    state.model = copy.deepcopy(full_model.model.visual)
    del full_model
    gc.collect()
    state.model = state.model.to(state.device).eval()

    return f"模型加载完成 → {state.device}"


# ──────────────────────────── 核心计算 ────────────────────────────

def extract_embeddings(image_pil):
    """
    提取图片的 patch embeddings

    Qwen2.5-VL 图片处理流程:
      原图 → Smart Resize (28 的倍数) → Patch Embedding (14×14)
      → ViT Transformer → Spatial Merge (2×2) → Merger 投影 → (N, 2048)

    返回:
        embeddings: (num_tokens, 2048) CPU tensor
        grid_h, grid_w: merger 后的网格尺寸
        resized_h, resized_w: 处理后的图片像素尺寸
    """
    processor = state.processor
    model = state.model  # 已经是 visual encoder

    # 直接使用 image_processor，避免 text 处理的副作用
    image_inputs = processor.image_processor(images=[image_pil], return_tensors="pt")
    pixel_values = image_inputs["pixel_values"].to(state.device)
    grid_thw = _get_image_grid_thw(image_inputs).to(state.device)

    with torch.no_grad():
        vision_out = model(pixel_values, grid_thw=grid_thw)
        # visual 模型直接返回 tensor (num_tokens, 2048)
        embeddings = vision_out if isinstance(vision_out, torch.Tensor) else vision_out[0]

    # 从 visual encoder config 获取参数
    patch_size = model.config.patch_size          # 14
    merge_size = model.config.spatial_merge_size  # 2

    h_patches = grid_thw[0, 1].item()
    w_patches = grid_thw[0, 2].item()

    return (
        embeddings.cpu(),
        h_patches // merge_size,     # grid_h
        w_patches // merge_size,     # grid_w
        h_patches * patch_size,      # resized_h
        w_patches * patch_size,      # resized_w
    )


def compute_cosine_similarity(embeddings):
    """计算 pair-wise cosine similarity 矩阵: (N, N)"""
    normed = F.normalize(embeddings.float(), p=2, dim=-1)
    return (normed @ normed.T).numpy()


# ──────────────────────────── 可视化渲染 ────────────────────────────

def _get_cmap(name):
    """兼容不同 matplotlib 版本的 colormap 获取方式"""
    try:
        return matplotlib.colormaps[name]
    except (AttributeError, KeyError):
        return cm.get_cmap(name)


def draw_grid(image, grid_h, grid_w):
    """在图片上叠加半透明白色网格线"""
    img = image.copy().convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    cell_w = w // grid_w
    cell_h = h // grid_h

    line_color = (255, 255, 255, 100)
    for i in range(grid_h + 1):
        draw.line([(0, i * cell_h), (w, i * cell_h)], fill=line_color, width=1)
    for j in range(grid_w + 1):
        draw.line([(j * cell_w, 0), (j * cell_w, h)], fill=line_color, width=1)

    return img.convert("RGB")


def create_heatmap(sims_2d, grid_row, grid_col):
    """
    在原图上叠加相似度热力图

    使用 numpy 向量化操作实现高效渲染:
      1. colormap 着色 → (grid_h, grid_w, 3) uint8
      2. np.repeat 上采样到图片尺寸
      3. alpha blending 混合
    """
    image = state.resized_image
    w, h = image.size
    cell_w, cell_h = state.cell_w, state.cell_h
    grid_h, grid_w = state.grid_h, state.grid_w

    # 归一化到 [0, 1]
    vmin, vmax = sims_2d.min(), sims_2d.max()
    sims_norm = (sims_2d - vmin) / (vmax - vmin + 1e-8)

    # colormap 着色
    cmap = _get_cmap("RdYlBu_r")
    colors = (cmap(sims_norm)[:, :, :3] * 255).astype(np.uint8)

    # 上采样到图片尺寸并裁剪到精确边界
    heatmap = np.repeat(np.repeat(colors, cell_h, axis=0), cell_w, axis=1)[:h, :w]

    # alpha blending: 原图 * (1-α) + 热力图 * α
    img_arr = np.array(image)
    alpha = 0.5
    blended = (img_arr * (1 - alpha) + heatmap * alpha).astype(np.uint8)

    # 黄色边框标记选中 patch
    y0, y1 = grid_row * cell_h, (grid_row + 1) * cell_h
    x0, x1 = grid_col * cell_w, (grid_col + 1) * cell_w
    bw = max(2, min(cell_w, cell_h) // 10)  # 边框宽度自适应
    blended[y0:y0 + bw, x0:x1] = [255, 255, 0]
    blended[y1 - bw:y1, x0:x1] = [255, 255, 0]
    blended[y0:y1, x0:x0 + bw] = [255, 255, 0]
    blended[y0:y1, x1 - bw:x1] = [255, 255, 0]

    return Image.fromarray(blended)


# ──────────────────────────── Gradio 事件处理 ────────────────────────────

def on_upload(image):
    """上传图片 → 提取 embeddings → 计算相似度 → 绘制网格"""
    if image is None:
        return None, None, "请上传图片"

    status = load_model()
    pil_image = Image.fromarray(image).convert("RGB")

    # 提取 patch embeddings
    embeddings, grid_h, grid_w, resized_h, resized_w = extract_embeddings(pil_image)

    # 计算 cosine similarity
    sim_matrix = compute_cosine_similarity(embeddings)

    # resize 到模型实际处理的像素尺寸
    resized = pil_image.resize((resized_w, resized_h), Image.LANCZOS)

    # 更新全局状态
    state.resized_image = resized
    state.grid_h = grid_h
    state.grid_w = grid_w
    state.sim_matrix = sim_matrix
    state.cell_h = resized_h // grid_h
    state.cell_w = resized_w // grid_w

    # 绘制网格叠加图
    grid_img = draw_grid(resized, grid_h, grid_w)

    info = (
        f"{status}\n"
        f"原图: {pil_image.size[0]}×{pil_image.size[1]} → "
        f"处理: {resized_w}×{resized_h}\n"
        f"Patch 网格: {grid_h}×{grid_w} = {grid_h * grid_w} tokens\n"
        f"每 token: {state.cell_w}×{state.cell_h} px  |  "
        f"Embedding: {embeddings.shape[1]}D\n\n"
        f"👇 点击左侧图片任意位置查看相似度热力图"
    )

    return np.array(grid_img), None, info


def on_click(evt: gr.SelectData):
    """点击图片 → 映射到 grid 坐标 → 渲染热力图"""
    if state.sim_matrix is None:
        return None, "请先上传图片"

    # 点击坐标 → grid 坐标
    click_x, click_y = evt.index
    row = min(max(int(click_y // state.cell_h), 0), state.grid_h - 1)
    col = min(max(int(click_x // state.cell_w), 0), state.grid_w - 1)
    idx = row * state.grid_w + col

    # 取出该 patch 与所有 patch 的相似度
    sims = state.sim_matrix[idx]
    sims_2d = sims.reshape(state.grid_h, state.grid_w)

    # 生成热力图
    heatmap = create_heatmap(sims_2d, row, col)

    # 统计信息（排除自身）
    others = np.delete(sims, idx)

    # 最相似的 5 个 patch
    top_indices = np.argsort(sims)[-6:][::-1]  # top 6 (含自身)
    top5_lines = []
    rank = 0
    for ti in top_indices:
        if ti == idx:
            continue
        rank += 1
        tr, tc = divmod(int(ti), state.grid_w)
        top5_lines.append(f"  #{rank}: patch({tr},{tc})  sim={sims[ti]:.4f}")
        if rank >= 5:
            break
    top5_text = "\n".join(top5_lines) if top5_lines else "  (无其他 patch)"

    info = (
        f"选中: patch({row}, {col})  索引={idx}\n"
        f"自相似度: {sims[idx]:.4f}\n"
        f"范围: [{others.min():.4f}, {others.max():.4f}]\n"
        f"均值: {others.mean():.4f}  中位数: {np.median(others):.4f}\n\n"
        f"最相似的 5 个 patch:\n{top5_text}"
    )

    return np.array(heatmap), info


# ──────────────────────────── Gradio 界面 ────────────────────────────

with gr.Blocks(
    title="Qwen2.5-VL Patch Similarity",
) as demo:
    gr.Markdown(
        "# 🔍 Qwen2.5-VL Image Patch Cosine Similarity\n"
        "上传图片 → 自动提取 patch embeddings → 点击查看相似度热力图\n\n"
        "红色 = 高相似度 | 蓝色 = 低相似度 | 黄框 = 选中的 patch"
    )

    with gr.Row():
        with gr.Column():
            upload = gr.Image(
                label="📷 上传图片",
                type="numpy",
                height=420,
            )
        with gr.Column():
            grid_view = gr.Image(
                label="🗺️ Patch 网格（点击选择）",
                type="numpy",
                height=420,
            )

    with gr.Row():
        with gr.Column():
            heatmap_view = gr.Image(
                label="🔥 相似度热力图",
                type="numpy",
                height=420,
            )
        with gr.Column():
            info_text = gr.Textbox(
                label="📊 分析信息",
                lines=14,
                interactive=False,
            )

    # 事件绑定
    upload.upload(
        fn=on_upload,
        inputs=[upload],
        outputs=[grid_view, heatmap_view, info_text],
    )

    grid_view.select(
        fn=on_click,
        outputs=[heatmap_view, info_text],
    )


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
