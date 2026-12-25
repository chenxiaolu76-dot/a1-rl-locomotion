# A1 实验交接与回放

需要写报告时，先看[实验记录](实验结果记录.md)。第 12 节给出三种子平地消融，第 14 节比较纯坡和混合采样，第 15、16 节记录课程训练和冻结模型复测，第 17 节记录平地、上坡和平台连续切换的测试。所有结果均来自 PyBullet 仿真，训练代码基于 `2361535`。

## 获取成果

首次下载可直接使用 GitHub 的 Code → Download ZIP，或在终端执行以下命令。已有仓库的同学在仓库根目录运行 `git pull --ff-only origin main` 即可。

```bash
git clone --depth 1 https://github.com/chenxiaolu76-dot/a1-rl-locomotion.git
cd a1-rl-locomotion
```

| 用途 | 文件 |
| --- | --- |
| 最终 5° 模型 | [41406 第二阶段](../a1-rl/runs/E4-course-41406-slope5-s0/) |
| 5° 复测原始数据 | [50 回合](../a1-rl/runs/E4-course-41406-slope5-s0/eval-slope5-seed500-n50-41407/episodes.csv) |
| 同一模型的平地复测 | [50 回合](../a1-rl/runs/E4-course-41406-slope5-s0/eval-slope0-seed500-n50-41407/episodes.csv) |
| 课程第一阶段 | [4.5° 模型](../a1-rl/runs/E4-course-41406-slope4.5-s0/) |
| 新版 E1 平地基线 | [完整奖励，训练种子 0](../a1-rl/runs/E1-flat-cpg-800k-v2-s0/) |
| 训练、消融与迁移数据 | [训练和评估目录](../a1-rl/runs/) · [诊断与补测](../a1-rl/reports/) · [模型清单](models.csv) |
| 报告插图 | [三种子验证曲线](figures/flat-validation.png) · [课程对照](figures/course-comparison.png) · [复测分布](figures/41407-retest.png) |
| 便于统计的 CSV | [平地 12 个模型](figures/flat-evaluation.csv) · [微调路线](figures/course-comparison.csv) · [复测 100 回合](figures/41407-episodes.csv) |

每个模型请保留同目录的 `config.json`、`completed.json` 和 `model.zip`。在仓库根目录运行 `python results/watch_a1.py --prepare` 可用标准库校验两个展示模型。运行 `python results/plot_a1_results.py` 可使用 Matplotlib 和中文字体重新生成图表，无需实验室备份。

## 查看训练曲线

下载仓库后，双击 [training.html](figures/training.html) 即可离线切换五组曲线。在 GitHub 页面上可以直接看各组 PNG。

[完整奖励](figures/learning-E1-flat.png) · [去平滑](figures/learning-E2-no-smooth.png) · [去能耗](figures/learning-E2-no-energy.png) · [硬切换](figures/learning-E2-hard-switch.png) · [坡度微调](figures/learning-course.png)

平地图左列为训练采样，右列为每 5 万步进行的 5 回合确定性验证。完整奖励组种子 1 在 40 万步时的速度精度为 82.3%，到 60 万步降至 −0.65%，同期验证仍全部坚持了 20 秒。坡度图每阶段只有三个验证点，最终表现请对照独立的评估回合。

在仓库根目录运行 `python results/plot_learning.py` 可从仓库内的日志重建这五张图和交互页面。需要 Matplotlib 和中文字体，如微软雅黑或 Noto Sans CJK。

## 打开仿真窗口

Windows 安装 Conda 后，在仓库根目录的 PowerShell 中运行下方命令。首次使用 `-Setup` 安装项目依赖，随后打开 5° 仿真。已有可用的 `a1-rl` 环境时省略 `-Setup`。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\results\Watch-A1.ps1 -Setup
```

后续可以将 `-Setup` 换为下表所列选项。Linux 桌面或已有项目 Python 环境时，按[安装说明](../a1-rl/README.md)配置后，在仓库根目录运行对应的 Python 命令。

| 场景 | PowerShell 选项 | Python 命令 |
| --- | --- | --- |
| 独立 CPG | `-Scene cpg` | `python results/watch_a1.py cpg` |
| E1 平地 | `-Scene flat` | `python results/watch_a1.py flat` |
| 课程最终模型爬 5° | `-Scene course` | `python results/watch_a1.py course` |
| 课程最终模型回到平地 | `-Scene course-flat` | `python results/watch_a1.py course --slope 0` |
| 平地 → 5° 上坡 → 平台 | `-Scene ramp` | `python results/watch_ramp.py` |

窗口初始暂停，点进窗口按空格播放或暂停，R 重新开始，Q 退出。最终模型默认种子 524，服务器 5° 复测中这一回合只剩 0.12 秒。可以用 `--seed 500` 切换初始条件。窗口只运行仿真，录屏自行操作。不同平台可能出现数值差异，报告统计以归档 CSV 为准。

### 连续地形回放

![连续地形回放](figures/ramp-preview.png)

默认展示课程第一阶段模型的种子 607。该回合从 20 次测试中按最低横向 RMS 选出，最大侧移 0.19 米。按 C 切换机位。用 `python results/watch_ramp.py --model stage2 --seed 607` 可比较第二阶段表现。复核整组时加上 `--check 20 --seed 600`，使用 `--angle 8` 可以测试 8° 坡段。

| 路线与模型 | 达标 | 平均耗时 | 最大绝对侧移均值 |
| --- | ---: | ---: | ---: |
| [5° 第一阶段](figures/ramp-stage1-5.csv) | 20/20 | 18.826 s | 0.572 m |
| [5° 第二阶段](figures/ramp-stage2-5.csv) | 20/20 | 18.581 s | 1.321 m |
| [8° 第二阶段](figures/ramp-stage2-8.csv) | 0/20 | 7.476 s 后摔倒 | 0.492 m |

8° 组提前终止，侧移不能与完整行程直接比较。三组逐回合数据和判定见[记录 17](实验结果记录.md#r17)。

## 复测与报告口径

下面两条命令从仓库根目录进入代码目录后运行。使用新输出目录，不会更新权重。重复运行请另取目录名。

```bash
cd a1-rl
python evaluate.py --model runs/E4-course-41406-slope5-s0/model.zip --slope 5 --seed 500 --episodes 50 --out reports/local-check-5
python evaluate.py --model runs/E4-course-41406-slope5-s0/model.zip --slope 0 --seed 500 --episodes 50 --out reports/local-check-0
```

- 5° 复测 50/50 在 24 秒内走完 8 米。平均时间余量 0.344 秒，平均横向 RMS 1.596 m。判定不限制横向偏移。
- 平地 50/50 坚持 20 秒。严格行走还要前进至少 8 米、速度精度至少 80%，通过 34/50。其余 16 次仅速度精度不足。
- 原 20 回合和新 50 回合共用训练种子 0 的同一模型。5° 合计 70/70，平地严格行走合计 44/70。课程第二阶段相对直接练 5° 的对照组多训练 49,152 步，不能把全部提升归因于课程顺序。
- 平地三种子消融包括 12 个独立训练模型。完整奖励种子 0 是坡度迁移的起点。最终模型在含 8° 坡段的连续地形上测试过，尚未评估全程恒定 8° 的表现。

## 数据处理说明

本轮归档包含 19 个实验的最终模型、训练配置、训练曲线、奖励权重、TensorBoard 数据及评估文件。保留历史基线。原始服务器备份、终端日志和训练中间检查点留在本地。

配置中的服务器路径改为项目相对路径。12 个平地模型的 SB3 压缩包仅将 `data` 内的 `tensorboard_log` 转为相对路径，策略和优化器文件逐字节保持一致。对应完成记录、父模型和评估引用采用发布版本 SHA-256，原始值见[校验清单](models.csv)。其他 7 个模型的压缩包保持原样。
