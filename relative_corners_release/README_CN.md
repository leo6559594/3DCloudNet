# Relative Corners 成果包说明

## 1. 包内内容

本包只保留当前最优的 `relative corners + train+val full-data` 方案所需文件，不包含数据集。

- `mini_pointnetpp_pipeline.py`
  主代码文件，包含训练、评估、导出与 `relative corners` 逻辑。
- `relative_corners_full_data_1000epoch_best.pt`
  当前最优 checkpoint。
- `relative_corners_full_data_1000epoch_history.json`
  训练过程记录。
- `relative_corners_full_data_1000epoch_test_metrics.json`
  当前最优模型的测试指标。
- `relative_corners_full_data_1000epoch_test_predictions.json`
  当前最优模型的测试预测明细。
- `run_relative_corners_export.py`
  复现实验结果导出的小脚本。
- `requirements.txt`
  最小依赖列表。

## 2. 当前最佳结果

这份成果包对应的是 `1000 epoch` 训练中的最佳 checkpoint，不是最后一个 epoch。

- 每个 epoch 对应 `45 steps`
- 共训练到 `45000 steps`
- 最佳 checkpoint 出现在：
  - `step 10350`
  - `epoch 230`

最佳测试结果：

- `test mean_iou = 0.04658979922533035`
- `test bbox_hits@0.5 = 2`
- `test bbox_hit_rate@0.5 = 0.025`
- `test max_iou = 0.5520003437995911`

## 3. 环境建议

建议环境：

- Python `3.9`
- `numpy < 2`
- `torch == 2.2.2`

如果队友自己安装 GPU 版 PyTorch，可以先按自己机器环境安装 PyTorch，再安装其余依赖。

## 4. 如何使用

### 4.1 仅查看已有结果

直接打开下面两个文件即可：

- `relative_corners_full_data_1000epoch_test_metrics.json`
- `relative_corners_full_data_1000epoch_test_predictions.json`

### 4.2 重新导出结果

把数据集放到和本包同级目录下：

```text
relative_corners_release/
  mini_pointnetpp_pipeline.py
  ...
ModelNet10/
ModelNet10-SO/
```

然后执行：

```powershell
python run_relative_corners_export.py
```

脚本会加载 `relative_corners_full_data_1000epoch_best.pt`，并重新导出测试指标和预测结果。

## 5. 注意事项

- 本包不包含 `ModelNet10/` 与 `ModelNet10-SO/`。
- 如果缺少数据集，代码无法重新评估，但不影响查看现成的 json 结果。
- 当前最佳结果来自 `relative corners` 路线，旧的 `mini-pointnet++ direct/prior` 路线没有保留进成果包。
