"""
VoxHammer 核心算法伪代码
========================
无训练的 3D 局部编辑框架，基于预训练的 TRELLIS 3D 生成模型。

核心思想：
  通过 Flow Matching 的反转（Inversion）获得源 3D 资产在噪声空间的表示，
  然后在去噪过程中用目标条件生成新内容，同时通过「潜在替换」和「KV 替换」
  两种机制保护未编辑区域的完整性。

表示空间：
  - ST 阶段（Sparse Structure）：64³ 密集体素网格上的占用预测
  - SLAT 阶段（Structured Latent）：稀疏体素上的局部潜在向量 {(z_i, p_i)}

所有修改仅在推理时通过动态替换 forward 函数实现，不需要重训练或微调。
"""

import torch
import torch.nn.functional as F
import numpy as np


# =============================================================================
# 第一部分：预处理 —— 从 3D 资产到体素表示
# =============================================================================

def preprocess_3d_asset(model_glb, mask_glb):
    """
    输入准备阶段：将 3D 资产转换为 VoxHammer 所需的体素化表示。

    流程：
      1. 多视角渲染（Blender, 150 视角）→ RGB 图像 + 相机参数
      2. 网格体素化 → 64³ 占用体素 (voxels.ply)
      3. DINOv2 多视图特征提取 + 3D 投影对齐 → 每个占用体素的特征向量
      4. 3D 掩码与体素网格求交 → 编辑区域体素 (voxels_delete.ply)
    """
    # Step 1: 多视角渲染
    images, cameras = blender_render(model_glb, num_views=150, resolution=512)

    # Step 2: 网格体素化到 64³
    coords_src = voxelize_mesh(model_glb, resolution=64)     # [N, 3] 整数坐标
    voxel_src = sparse_to_dense(coords_src, resolution=64)   # [1, 1, 64, 64, 64]

    # Step 3: DINOv2 特征提取并与体素对齐
    # 对每张渲染图提取 patch token，通过相机参数投影到 3D 体素空间
    features = extract_dino_features(images, cameras, coords_src)  # [N, C_dino]

    # Step 4: 确定编辑区域
    # mask_glb 定义了一个 3D 包围体，与预设的 64³ 网格求交
    coords_delete = intersect_mask_with_grid(mask_glb, resolution=64)
    coords_preserve = set_difference(coords_src, coords_delete)  # Ω_keep

    return voxel_src, coords_src, coords_preserve, coords_delete, features


# =============================================================================
# 第二部分：掩码构建 —— 论文 Sec.3.3 的 M^ss 和 W
# =============================================================================

def build_st_masks(coords_preserve, image_mask_2d):
    """
    为 ST 阶段构建四级掩码（论文 Figure 3 左半部分）。

    1) voxel_mask [1,1,64,64,64]：
       体素级编辑掩码。保留=0，编辑=1。
       用于 ST 去噪后合并：voxel = new * mask + src * (1-mask)

    2) ss_latent_mask M^ss [1,8,16,16,16]：
       潜在空间掩码（64→16 经过两次 patchify）。
       用于每步潜在替换（公式 4）：z_t ← M^ss ⊙ z_t + (1-M^ss) ⊙ ẑ_t

    3) ss_self_kv_mask W^self [1, num_heads, 4096, head_dim]：
       Self-Attention 的 KV 替换权重（公式 6,7）。
       patch 内只要有任一保留体素即标记为保留。

    4) cross_kv_mask W^cross [1, num_heads, 1374, head_dim]：
       Cross-Attention 的 KV 替换权重。
       从 518×518 图像掩码映射到 37×37 的 DINOv2 patch token 空间。
    """
    # 体素掩码
    voxel_mask = ones(1, 1, 64, 64, 64)
    voxel_mask[coords_preserve] = 0                     # 保留区域标 0

    # M^ss：两次 patchify (64→32→16)，对 patch 内所有体素做 all() 判定
    # 只有 patch 内全为编辑区(=1)时，该 patch 才标记为编辑
    ss_latent_mask = patchify_and_reduce(voxel_mask)    # [1, 8, 16, 16, 16]

    # 可选 soft mask：将硬边界换为 dilation + Gaussian blur 的平滑过渡
    if use_soft_mask:
        ss_latent_mask = avg_pool3d(
            make_soft_mask3d(voxel_mask, dilation=2, sigma=1.0),
            kernel_size=4
        )

    # W^self：从 ss_latent_mask 展平到注意力维度
    ss_self_kv_mask = reshape_to_attention_dims(ss_latent_mask)

    # W^cross：2D 图像掩码 → DINOv2 patch 空间
    cross_kv_mask = image_mask_to_patch_tokens(image_mask_2d)

    return voxel_mask, ss_latent_mask, ss_self_kv_mask, cross_kv_mask


def build_slat_masks(coords_target, coords_preserve):
    """
    为 SLAT 阶段构建稀疏 KV 替换掩码。

    SLAT 操作在稀疏体素上，KV 替换通过坐标匹配实现（而非密集掩码乘法）。
    将保留区域坐标下采样到 SLAT 分辨率空间（factor=2），去重后返回。
    """
    slat_kv_mask = downsample_coords(coords_preserve, factor=2)
    slat_kv_mask = unique(slat_kv_mask)
    return slat_kv_mask


# =============================================================================
# 第三部分：RF-Solver —— 二阶 Taylor 改进的 Euler 采样（论文公式 1,2）
# =============================================================================

def rf_solver_step(model, x_t, t, t_next, cond, cfg_strength, kv_cache, kv_mask):
    """
    单步 RF-Solver：二阶 Taylor 展开的 Euler 更新。

    标准 Euler：  x_{t+h} = x_t + h · f_θ(x_t, t)
    RF-Solver：   x_{t+h} = x_t + h · f_θ(x_t, t) + ½h² · ∂_t f_θ(x_t, t)

    时间导数 ∂_t f_θ 通过中间点有限差分近似：
      ∂_t f_θ ≈ [f_θ(x_{t+h/2}, t+h/2) - f_θ(x_t, t)] / (h/2)

    相比标准 Euler，RF-Solver 用 2× 模型调用换取显著更高的反转精度，
    对保持未编辑区域的保真度至关重要。
    """
    h = t_next - t

    # 第一次调用：当前点预测
    v_t = model_with_cfg(model, x_t, t, cond, cfg_strength,
                         kv_cache, kv_mask, order=1)

    # 中间点估计
    x_mid = x_t + (h / 2) * v_t
    t_mid = t + h / 2

    # 第二次调用：中间点预测
    v_mid = model_with_cfg(model, x_mid, t_mid, cond, cfg_strength,
                           kv_cache, kv_mask, order=2)

    # 有限差分估计时间导数
    dv_dt = (v_mid - v_t) / (h / 2)

    # 二阶 Taylor 更新
    x_next = x_t + h * v_t + 0.5 * h**2 * dv_dt

    return x_next


def model_with_cfg(model, x, t, cond, cfg_strength, kv_cache, kv_mask, order):
    """
    带 Late-time CFG 的模型推理（论文公式 3）。

    仅在 t ∈ [0.5, 1.0] 时应用 Classifier-Free Guidance：
      f_cfg = (1+ω) · f_θ(x, t, c_pos) - ω · f_θ(x, t, c_neg)

    早期步骤（t < 0.5）不使用 CFG，以保留反转的可逆性。
    """
    if 0.5 <= t <= 1.0:
        pred_pos = model(x, t, cond["pos"], kv_cache, kv_mask, t, order, pos=1)
        pred_neg = model(x, t, cond["neg"], kv_cache, kv_mask, t, order, pos=0)
        return (1 + cfg_strength) * pred_pos - cfg_strength * pred_neg
    else:
        return model(x, t, cond["pos"], kv_cache, kv_mask, t, order, pos=1)


# =============================================================================
# 第四部分：KV 缓存与替换 —— 论文 Sec.3.2/3.3 的核心机制
# =============================================================================

def attention_with_kv_replacement(q, k, v, kv_cache, kv_mask, timestep, layer_id):
    """
    注意力层中的 KV 缓存与替换（论文公式 6,7）。

    反转时（kv_mask=None）：
      正常计算 K/V 后缓存到字典中，key 格式为 "{timestep}_{layer}_{type}"

    编辑时（kv_mask≠None）：
      对每个注意力层的 K 和 V 执行掩码混合：
        K = W ⊙ K_new + (1-W) ⊙ K_cached     (公式 6)
        V = W ⊙ V_new + (1-W) ⊙ V_cached     (公式 7)

      W 是编辑权重：编辑区域=1（使用新条件生成的 KV），
                    保留区域=0（使用源条件反转时缓存的 KV）。

    [ST 阶段] K/V 是密集张量，直接做逐元素掩码乘法。
    [SLAT 阶段] K/V 是 SparseTensor，需通过坐标匹配找到保留区域的对应位置。
    """
    key = f"{timestep}_{layer_id}"

    if kv_mask is None:
        # 反转阶段：缓存 KV 到 CPU（节省 GPU 显存）
        kv_cache[f"{key}_k"] = k.cpu()
        kv_cache[f"{key}_v"] = v.cpu()
    else:
        # 编辑阶段：KV 替换
        k_cached = kv_cache[f"{key}_k"].cuda()
        v_cached = kv_cache[f"{key}_v"].cuda()

        # ST 阶段（密集）：直接掩码乘法
        k = kv_mask * k + (1 - kv_mask) * k_cached
        v = kv_mask * v + (1 - kv_mask) * v_cached

        # SLAT 阶段（稀疏）：通过坐标匹配替换
        # idx_new, idx_cached = coordinate_match(k.coords, k_cached.coords, preserve_coords)
        # k.feats[idx_new] = k_cached.feats[idx_cached]

    return scaled_dot_product_attention(q, k, v)


# =============================================================================
# 第五部分：ST 阶段 —— 稀疏结构预测（64³ 密集体素）
# =============================================================================

def st_stage(pipeline, voxel_src, cond_src, cond_tgt, masks, cfg):
    """
    ST 阶段：在 64³ 密集体素网格上预测稀疏结构。

    Phase 1 - 反转（Sec.3.2）：
      从源体素编码出发，沿 t: 0→1 方向反转到终端噪声。
      每步缓存潜在向量 {ẑ_t} 和 KV 张量。

    Phase 2 - 编辑去噪（Sec.3.3）：
      从终端噪声出发，以目标条件沿 t: 1→0 方向去噪。
      每步执行：
        a) 潜在替换（公式 4）：z_t ← M^ss ⊙ z_t + (1-M^ss) ⊙ ẑ_t
        b) KV 替换（公式 6,7）：K = W⊙K_new + (1-W)⊙K_cached
        c) RF-Solver 一步更新
      去噪完成后用体素掩码合并：voxel = new * mask + src * (1-mask)
    """
    voxel_mask, ss_latent_mask, self_kv_mask, cross_kv_mask = masks
    encoder = pipeline.models["sparse_structure_encoder"]
    decoder = pipeline.models["sparse_structure_decoder"]
    flow_model = pipeline.models["sparse_structure_flow_model"]

    # --- Phase 1: 反转 ---
    z_0 = encoder(voxel_src)                       # 编码源体素到潜在空间
    timesteps = linspace(0, 1, steps=25)           # 0 → 1（数据 → 噪声）
    latent_cache = {}
    kv_cache = {}
    z_t = z_0

    for t, t_next in pairs(timesteps):
        latent_cache[t_next] = z_t.cpu()           # 缓存当前步潜在
        z_t = rf_solver_step(
            flow_model, z_t, t, t_next,
            cond_src, cfg[0],
            kv_cache, kv_mask=None                 # None → 触发 KV 缓存
        )
    noise = z_t                                    # 终端噪声

    # --- Phase 2: 编辑去噪 ---
    timesteps_reverse = linspace(1, 0, steps=25)   # 1 → 0（噪声 → 数据）
    z_t = noise

    for t, t_next in pairs(timesteps_reverse):
        # 潜在替换（公式 4）
        z_t = ss_latent_mask * z_t + (1 - ss_latent_mask) * latent_cache[t].cuda()

        # RF-Solver 步进（内部自动执行 KV 替换）
        z_t = rf_solver_step(
            flow_model, z_t, t, t_next,
            cond_tgt, cfg[1],
            kv_cache, kv_mask=(self_kv_mask, cross_kv_mask)
        )

    voxel_new = decoder(z_t)

    # 体素合并：保留区域(mask=0)用源体素，编辑区域(mask=1)用新体素
    voxel_result = voxel_new * voxel_mask + voxel_src * (1 - voxel_mask)

    coords_target = extract_active_voxels(voxel_result)
    return coords_target, latent_cache, kv_cache


# =============================================================================
# 第六部分：SLAT 阶段 —— 精细几何和纹理（稀疏体素）
# =============================================================================

def slat_stage(pipeline, slat_src, coords_target, coords_preserve,
               cond_src, cond_tgt, slat_kv_mask, cross_kv_mask, cfg):
    """
    SLAT 阶段：在稀疏体素上生成精细几何和纹理。

    与 ST 阶段的关键区别：
      1. 操作在 SparseTensor 上（仅活跃体素），而非密集网格
      2. 反转仅对保留区域 Ω_keep 执行（而非全部体素）
      3. 去噪在新结构 coords_target 上进行（可能包含新增体素）
      4. KV 替换通过坐标匹配实现，而非密集掩码乘法

    Phase 1 - 反转保留区域：
      从 SLAT 中提取 Ω_keep 的特征子集，归一化后反转到噪声空间。

    Phase 2 - 编辑去噪：
      在 coords_target 上初始化随机噪声，以目标条件去噪。
      每步执行稀疏潜在替换和稀疏 KV 替换。
      去噪后用源 SLAT 特征覆盖保留区域，确保完全保真。
    """
    flow_model = pipeline.models["slat_flow_model"]
    mean, std = pipeline.slat_normalization["mean"], pipeline.slat_normalization["std"]

    # --- Phase 1: 反转保留区域 ---
    if coords_preserve is empty:
        # 无保留区域 → 退化为全区域编辑，跳过反转
        latent_cache, kv_cache = {}, {}
    else:
        slat_keep = extract_subset(slat_src, coords_preserve)   # 提取 Ω_keep
        slat_keep = (slat_keep - mean) / std                    # 归一化
        z_t = slat_keep
        latent_cache, kv_cache = {}, {}
        timesteps = linspace(0, 1, steps=25)

        for t, t_next in pairs(timesteps):
            latent_cache[t_next] = z_t.cpu()
            z_t = rf_solver_step(
                flow_model, z_t, t, t_next,
                cond_src, cfg[2],
                kv_cache, kv_mask=None
            )

    # --- Phase 2: 在新结构上去噪 ---
    noise = SparseTensor(
        feats=randn(len(coords_target), C),
        coords=coords_target
    )
    z_t = noise
    timesteps_reverse = linspace(1, 0, steps=25)

    for t, t_next in pairs(timesteps_reverse):
        # 稀疏潜在替换（公式 5）：∀u ∈ Ω_keep: z_t[u] ← ẑ_t[u]
        if latent_cache:
            idx_new, idx_cached = coordinate_match(
                z_t.coords, latent_cache[t].coords, coords_preserve
            )
            feats = z_t.feats.clone()
            feats[idx_new] = latent_cache[t].feats[idx_cached]
            z_t = z_t.replace(feats)

        z_t = rf_solver_step(
            flow_model, z_t, t, t_next,
            cond_tgt, cfg[3],
            kv_cache, kv_mask=(slat_kv_mask, cross_kv_mask)
        )

    slat_result = z_t * std + mean                  # 反归一化

    # 最终特征覆盖：保留区域用原始 SLAT 特征，确保未编辑区域完全保真
    if coords_preserve is not empty:
        idx_result, idx_src = coordinate_match(
            slat_result.coords, slat_src.coords, coords_preserve
        )
        feats = slat_result.feats.clone()
        feats[idx_result] = slat_src.feats[idx_src]
        slat_result = slat_result.replace(feats)

    return slat_result


# =============================================================================
# 第七部分：完整 Pipeline —— 论文 Figure 3
# =============================================================================

def voxhammer_edit(
    model_glb,           # 源 3D 模型 (.glb)
    mask_glb,            # 3D 编辑区域掩码 (.glb)
    condition,           # 目标条件：编辑后图像 或 文本描述
    source_condition,    # 源条件：源图像 或 源文本描述
    output_path,         # 输出路径
):
    """
    VoxHammer 完整编辑流程。

    ┌──────────────────────────────────────────────────────────────────┐
    │                     VoxHammer Pipeline                          │
    │                                                                  │
    │  输入: model.glb + mask.glb + 条件（图像/文本）                   │
    │                                                                  │
    │  ┌─── 预处理 ───────────────────────────────────────────────┐    │
    │  │ 多视角渲染 → 体素化 → DINOv2 特征 → 掩码求交            │    │
    │  └──────────────────────────────────────────────────────────┘    │
    │                         ↓                                        │
    │  ┌─── ST 阶段（结构编辑）──────────────────────────────────┐    │
    │  │                                                          │    │
    │  │  源体素 ──encoder──→ z_0                                  │    │
    │  │                       │                                   │    │
    │  │              反转(RF-Solver) t: 0→1                       │    │
    │  │            缓存 {ẑ_t} 和 {KV^st}                         │    │
    │  │                       │                                   │    │
    │  │                       ↓                                   │    │
    │  │                   终端噪声 z_T                             │    │
    │  │                       │                                   │    │
    │  │              去噪(RF-Solver) t: 1→0                       │    │
    │  │          每步: 潜在替换 + KV替换                           │    │
    │  │                       │                                   │    │
    │  │                       ↓                                   │    │
    │  │  编辑后体素 ← 新体素 × M + 源体素 × (1-M)                 │    │
    │  └──────────────────────────────────────────────────────────┘    │
    │                         ↓                                        │
    │  ┌─── SLAT 阶段（纹理/几何精化）──────────────────────────┐    │
    │  │                                                          │    │
    │  │  保留区域 SLAT ──归一化──→ 反转 ──→ 缓存 {ẑ_t}, {KV}    │    │
    │  │                                                          │    │
    │  │  新结构上随机噪声 ──去噪──→ 稀疏潜在替换 + 稀疏KV替换    │    │
    │  │                                                          │    │
    │  │  去噪结果 ──保留区域特征覆盖──→ 最终 SLAT                │    │
    │  └──────────────────────────────────────────────────────────┘    │
    │                         ↓                                        │
    │  ┌─── 解码 & 导出 ────────────────────────────────────────┐    │
    │  │ decode_slat → Gaussian + Mesh → GLB                     │    │
    │  └──────────────────────────────────────────────────────────┘    │
    │                                                                  │
    │  输出: output.glb                                                │
    └──────────────────────────────────────────────────────────────────┘
    """

    # ========== 0. 动态注入 ==========
    # 将自定义的 attention forward（含 KV 缓存/替换逻辑）绑定到预训练模型
    # 通过 MethodType 实现，不修改模型权重
    inject_custom_forwards(pipeline)

    # ========== 1. 预处理 ==========
    voxel_src, coords_src, coords_preserve, coords_delete, features = \
        preprocess_3d_asset(model_glb, mask_glb)

    slat_src = slat_encoder(features)               # DINOv2 特征 → SLAT

    cond_src = get_condition(source_condition)       # 编码源条件
    cond_tgt = get_condition(condition)              # 编码目标条件

    # ========== 2. 构建掩码 ==========
    st_masks = build_st_masks(coords_preserve, image_mask_2d)
    slat_masks = build_slat_masks(coords_target=None, coords_preserve=coords_preserve)

    # ========== 3. ST 阶段 ==========
    coords_target, _, _ = st_stage(
        pipeline, voxel_src,
        cond_src, cond_tgt,
        st_masks, cfg=[5.0, 6.0, 0.0, 0.0]
    )

    # ========== 4. SLAT 阶段 ==========
    slat_result = slat_stage(
        pipeline, slat_src, coords_target, coords_preserve,
        cond_src, cond_tgt,
        slat_masks, cross_kv_mask=st_masks[3],
        cfg=[5.0, 6.0, 0.0, 0.0]
    )

    # ========== 5. 解码导出 ==========
    gaussian, mesh = decode_slat(slat_result)
    glb = to_glb(gaussian, mesh, simplify=0.95, texture_size=1024)
    glb.export(output_path)


# =============================================================================
# 附录：关键设计决策总结
# =============================================================================
"""
1. 为什么用 RF-Solver 而不是标准 Euler？
   标准 Euler 的反转误差会在 25 步采样中快速累积，导致重建失真。
   RF-Solver 用 2× 模型调用的代价换取显著更高的反转精度，
   使得未编辑区域能近乎无损地往返（invert→denoise）。

2. 为什么分 ST 和 SLAT 两个阶段？
   这是 TRELLIS 的原始设计：ST 预测哪些体素被占用（结构），
   SLAT 在占用体素上生成精细几何和纹理（外观）。
   VoxHammer 对两个阶段分别实现反转+编辑，保持了该两阶段架构。

3. 潜在替换 vs KV 替换的互补性：
   - 潜在替换（公式 4,5）直接在潜在空间保护未编辑区域的「内容」
   - KV 替换（公式 6,7）在注意力层保护未编辑区域的「上下文影响」
   两者缺一不可：仅用潜在替换会因注意力泄漏导致编辑区域影响保留区域；
   仅用 KV 替换则无法阻止潜在空间本身的漂移。

4. Late-time CFG：
   仅在 t ∈ [0.5, 1.0] 使用 CFG，避免早期步骤引入的非可逆性
   破坏反转↔去噪的对称性。

5. Soft Mask（可选）：
   硬掩码的编辑/保留边界可能产生接缝。Soft mask 通过 3D 膨胀 +
   Gaussian 模糊在边界处形成平滑过渡带，改善视觉连续性。

6. 内存优化：
   KV 缓存存储在 CPU 内存（而非 GPU），编辑时按需移回 GPU。
   ST/SLAT 阶段之间主动释放中间变量和 gc.collect()。
"""
