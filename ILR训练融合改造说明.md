# MeaCap_InvLM 训练阶段引入 ILR 融合改造说明

## 1. 改造目标

本次改造将 IFCap 的 Image-Like Retrieval (ILR) 思路引入 `MeaCap_InvLM` 的训练流程，实现如下链路：

1. 当前 batch 得到 `query_features`（CLIP text/image feature）
2. ILR 检索得到 `neighbor_feats`（`batch, k, 512`）
3. 执行特征加权聚合（`w1/w2` 融合，可选噪声）
4. 将 `fused_feat` 输入 Projector（`mapping_network`）
5. 得到 soft prompt，与 hard prompt 拼接后输入 GPT2 训练

---

## 2. 代码改动总览

本次仅修改以下 3 个文件：

- `ClipCap.py`
- `CaptionsDataset.py`
- `main.py`

保持了兼容性：不启用 `--use_ilr` 时，训练逻辑与原版一致。

---

## 3. 关键改动细节

## 3.1 `ClipCap.py`

### 新增函数

- `feature_aggregation(target_feat, neighbor_feats, w1, w2, noise_std)`
  - 输入：
    - `target_feat`: `(batch, hidden)`
    - `neighbor_feats`: `(batch, k, hidden)`
  - 处理：
    1. 计算邻居均值 `neighbor_mean`
    2. 归一化后按 `w1/w2` 融合
    3. 可选加噪（`noise_std`）
    4. 输出再次归一化

### `ClipCaptionModel` 新增参数

- `use_ilr: bool = False`
- `ilr_w1: float = 0.8`
- `ilr_w2: float = 0.2`
- `ilr_noise_std: float = 0.0`

### `ClipCaptionModel.forward(...)` 新增输入

- `neighbor_features: Optional[torch.Tensor] = None`

当 `use_ilr=True` 且提供 `neighbor_features` 时，会先调用 `feature_aggregation`，再进入 `mapping_network` 生成 soft prompt。

---

## 3.2 `CaptionsDataset.py`

### 新增 ILR 数据读取逻辑

- 新增参数读取：
  - `args.use_ilr`
  - `args.rt_path`
  - `args.k`
- 当 `use_ilr=True` 时：
  - 读取 `rt_path`（JSON）
  - 构建 `caption -> feature` 映射
  - 对每个样本返回 `neighbor_feats`

### `__getitem__` 新返回项

在原返回基础上增加：

- `neighbor_feats`（`k x hidden`）

### `collate(...)` 新返回项

在原返回基础上增加：

- `stacked_neighbor_feats`（`batch x k x hidden`）

### 约束

启用 ILR 时，当前实现要求 `--using_clip_features`，否则会报错提示。

---

## 3.3 `main.py`

### 训练循环更新

从 dataloader 解包新增 `neighbor_feats`，并在模型前向时传入：

- hard prompt 分支：`model(..., masks, neighbor_feats)`
- 非 hard prompt 分支：`model(..., mask=masks, neighbor_features=neighbor_feats)`

### 新增命令行参数

- `--use_ilr`：开启 ILR 融合
- `--rt_path`：检索结果 JSON 路径
- `--k`：每条样本使用的邻居数
- `--ilr_w1`：目标特征权重
- `--ilr_w2`：邻居均值权重
- `--ilr_noise_std`：融合后噪声标准差

---

## 4. ILR 输入文件格式要求

`--rt_path` 对应 JSON 文件需满足：

```json
{
  "A man riding a bike.": [
    "A person is riding a bicycle on the street.",
    "A cyclist rides through a city road.",
    "..."
  ],
  "A dog running in grass.": [
    "A brown dog runs across a field.",
    "..."
  ]
}
```

注意事项：

- key 必须与训练集 caption 文本可对齐（当前使用 `rstrip()` 对齐）
- value 建议长度不小于 `k`
- 若不足 `k`，代码会自动用当前 caption 回填

---

## 5. 训练使用示例

```bash
python main.py \
  --using_clip_features \
  --using_hard_prompt \
  --soft_prompt_first \
  --use_ilr \
  --rt_path ./annotations/coco/coco_train_seed30_var0.04.json \
  --k 5 \
  --ilr_w1 0.8 \
  --ilr_w2 0.2 \
  --ilr_noise_std 0.01 \
  --path_of_datasets ./annotations/coco/coco_with_entities.pickle \
  --out_dir ./checkpoints/train_coco_ilr \
  --prefix coco_prefix_ilr
```

---

## 6. 推荐参数与调参建议

- 初始推荐：
  - `w1=0.8, w2=0.2, noise_std=0.01, k=5`
- 若检索质量高，可提高 `w2`（如 `0.3`）
- 若检索噪声大，降低 `w2` 或关闭噪声注入
- 建议先固定其他超参，仅做 `w1/w2/k` 网格搜索

---

## 7. 与原训练流程兼容性

- 不加 `--use_ilr`：完全按原逻辑训练
- 加 `--use_ilr`：
  - 必须提供 `--rt_path`
  - 建议配合 `--using_clip_features`

---

## 8. 常见问题排查

- `Please provide --rt_path when --use_ilr is enabled.`
  - 未传 `--rt_path`

- `ILR training currently requires --using_clip_features ...`
  - 未加 `--using_clip_features`

- 训练中出现邻居映射空值
  - 检查 `rt_path` 的 key 是否与训练 caption 文本一致

- 融合后效果下降
  - 降低 `w2`
  - 关闭或减小 `ilr_noise_std`
  - 降低 `k`

---

## 9. 回滚方式

若需快速回退到原始训练方式，只需移除以下参数：

- `--use_ilr`
- `--rt_path`
- `--k`
- `--ilr_w1`
- `--ilr_w2`
- `--ilr_noise_std`

即可恢复原始训练路径（不使用 ILR 融合）。
