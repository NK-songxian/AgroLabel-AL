# SAHI + TTA 预标注增强：阴性结论报告

日期：2026-12-01
环境：AutoDL RTX PRO 6000（98GB），ultralytics 8.4.177
模型：B6 `yolo26x_1280_best.pt`
数据：PlantSeg test 随机子样 300 张（seed=42），尺寸中位 655×511，86% 图像长边 ≤1280px

## 1. 实验目的

验证路线 A「B6 + SAHI 切片 + TTA」能否提升预标注质量，验收门槛：

- mAP50 ≥ 0.436（相对 baseline 0.366 提升 +0.02）
- 小目标 AP 提升 +5pt
- P95 ≤ 300ms

## 2. 核心结果

| 模式 | mAP50 | mAP50-95 | small AP | 预测数 | P95 延迟 |
|---|---:|---:|---:|---:|---:|
| baseline（整图 1280） | **0.3662** | **0.2127** | **0.1158** | 1763 | 45.5 ms |
| SAHI（640 切片，overlap 0.2） | 0.2312 | 0.1314 | 0.1033 | 2867 | 278.5 ms |
| SAHI + TTA（翻转三视图） | 0.0677 | 0.0264 | 0.0260 | 4030 | 827.6 ms |

## 3. 阈值敏感性扫描（离线复用预测，无二次推理）

| 模式 | 最优配置 | mAP50 | 说明 |
|---|---|---:|---|
| SAHI | conf 0.25 / NMS 0.6 | 0.2264 | 仍低于 baseline 0.140 |
| SAHI + TTA | conf 0.25 / NMS 0.6 | 0.0654 | 仍低于 baseline 0.301 |

调参不能扭转结论，排除「阈值设置不当」的解释。

## 4. 正确性验证

排除实现 bug：

1. `masks.xy` 坐标验证：原图 vs 水平翻转后还原，误差 2.5px（插值级别），坐标映射正确。
2. 切片坐标偏移与裁剪逻辑正确；NMS 合并逻辑正确。
3. 评估口径与项目 COCOeval 一致（pycocotools segm）。

## 5. 根因分析

1. **数据分布不匹配**：86% 测试图长边 ≤1280px，B6 整图推理已经把小图放大到 1280，SAHI 再切 640 反而丢失上下文。
2. **假阳性放大**：切片和翻转使预测数增加 63% / 129%，新增预测主要是假阳性，NMS 无法完全滤除。
3. **与既有证据一致**：此前「预测框 + SAM3 只有 0.034」也说明当前瓶颈不是分辨率或上下文，而是检测/分割头本身对病斑的判别能力。

## 6. 判定

**路线 A 阴性，止损。不进入比赛报告的方法增益部分，仅作为「已验证并排除的路线」写入方法论章节。**

预标注质量提升应转向：

- 路线 C：AL 难例 + B6 增量微调（用 g1–g4 新标注数据，固定 test 评估）
- 路线 B：窄化 SAM3-LoRA 边界精修（低优先级 pilot，2 轮无 +0.01 即停）

## 7. 复现

```bash
# 本地
python tools_local/prepare_cloud_subset.py
python tools_local/make_cloud_script.py
# 云端
cd /root/autodl-tmp/sahi_pilot
/root/miniconda3/bin/python -u tools/sahi_tta_cloud.py \
  --limit 300 --slice 640 --overlap 0.2 --modes baseline,sahi,sahi_tta --seed 42
# 离线阈值扫描
python tools_local/sahi_sweep.py
```

产物：`runtime/sahi_tta_pilot/cloud_results/summary.json` 及各模式 `_pred_*.json`。
