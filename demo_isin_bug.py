"""
演示 torch.isin 的错误用法与正确修复。

场景：在 64^3 体素网格中，从 coords_src（源体素坐标）里
      减去 coords_delete（要删除的体素坐标），得到 coords_preserve。
"""

import torch

# ── 构造示例数据 ──────────────────────────────────────────────────────────────
# 模拟 64^3 网格中的一小块源体素（5个点）
coords_src = torch.tensor([
    [10, 20, 30],
    [10, 21, 31],
    [10, 22, 32],
    [11, 20, 30],
    [15, 25, 35],
], dtype=torch.int32)

# 要删除的体素（只有2个）
coords_delete = torch.tensor([
    [10, 20, 30],   # 应该被删除
    [11, 20, 30],   # 应该被删除
], dtype=torch.int32)

print("coords_src (5个体素):")
print(coords_src)
print("\ncoords_delete (2个，应删除 [10,20,30] 和 [11,20,30]):")
print(coords_delete)
print("\n期望保留: [10,21,31]  [10,22,32]  [15,25,35]")
print("=" * 60)

# ── 错误用法（原始代码）───────────────────────────────────────────────────────
wrong_mask = torch.isin(coords_src, coords_delete).all(dim=1)
coords_preserve_wrong = coords_src[~wrong_mask]

print("\n[错误] torch.isin 逐元素检查后 .all(dim=1):")
print("  isin 逐元素结果:")
print(torch.isin(coords_src, coords_delete))
print("  .all(dim=1) 结果 (被误判为delete的行):", wrong_mask.tolist())
print("  coords_preserve（错误）:", coords_preserve_wrong.tolist())
print(f"  → 保留了 {len(coords_preserve_wrong)} 个体素（期望 3 个）")

# 分析：coords_delete 中出现过的标量值有 {10, 11, 20, 30}
# [10, 21, 31] → isin: [T, F, F] → all = False ✓（侥幸正确）
# [10, 22, 32] → isin: [T, F, F] → all = False ✓（侥幸正确）
# [15, 25, 35] → isin: [F, F, F] → all = False ✓（侥幸正确）
# 这个小例子恰好没出错，来加大 coords_delete 的范围
print()
print("─" * 60)
print("加大 coords_delete 范围（覆盖更多坐标值），模拟真实场景...")

# 模拟真实情况：delete 区域覆盖一定体积，包含大量不同坐标值
coords_delete_large = torch.stack([
    torch.randint(0, 10, (200,)),   # x: 0~9
    torch.randint(0, 64, (200,)),   # y: 0~63
    torch.randint(0, 64, (200,)),   # z: 0~63
], dim=1).int()

wrong_mask2 = torch.isin(coords_src, coords_delete_large).all(dim=1)
print(torch.isin(coords_src, coords_delete_large))
print(wrong_mask2)
coords_preserve_wrong2 = coords_src[~wrong_mask2]

print(f"  coords_delete_large 包含的唯一 x 值: {coords_delete_large[:,0].unique().numel()} 个")
print(f"  coords_delete_large 包含的唯一 y 值: {coords_delete_large[:,1].unique().numel()} 个")
print(f"  coords_delete_large 包含的唯一 z 值: {coords_delete_large[:,2].unique().numel()} 个")
print(f"  被误判为 delete 的行: {wrong_mask2.tolist()}")
print(f"  coords_preserve（错误）: {coords_preserve_wrong2.tolist()}")
print(f"  → 保留了 {len(coords_preserve_wrong2)} 个体素（期望 3-5 个）★ coords_preserve 可能为空！")

print()
print("=" * 60)

# ── 正确用法（修复后）─────────────────────────────────────────────────────────
def coords_to_1d(coords, grid=64):
    return coords[:, 0].long() * grid * grid + coords[:, 1].long() * grid + coords[:, 2].long()

# 用原始的 coords_delete
delete_1d = coords_to_1d(coords_delete)
src_1d    = coords_to_1d(coords_src)
correct_mask = torch.isin(src_1d, delete_1d)
coords_preserve_correct = coords_src[~correct_mask]

print("\n[正确] 先编码为 1D 索引，再 torch.isin 行级别匹配:")
print(f"  src_1d:    {src_1d.tolist()}")
print(f"  delete_1d: {delete_1d.tolist()}")
print(f"  被标记为 delete: {correct_mask.tolist()}")
print(f"  coords_preserve（正确）:\n{coords_preserve_correct}")
print(f"  → 保留了 {len(coords_preserve_correct)} 个体素（期望 3 个）✓")

# 用 coords_delete_large
delete_large_1d = coords_to_1d(coords_delete_large)
correct_mask2 = torch.isin(src_1d, delete_large_1d)
coords_preserve_correct2 = coords_src[~correct_mask2]
print()
print(f"  使用 coords_delete_large 时:")
print(f"  被标记为 delete: {correct_mask2.tolist()}")
print(f"  coords_preserve（正确）:\n{coords_preserve_correct2}")
print(f"  → 保留了 {len(coords_preserve_correct2)} 个体素 ✓")
