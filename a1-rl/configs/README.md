# 实验配置文件

## 第二轮实验配置

| 文件 | 模式 | 用途 |
| --- | --- | --- |
| `e1_flat_cpg_800k_v2.json` | staged / run | 完整平地基线，关闭早停 |
| `e2_{no_smooth,no_energy,hard_switch}_cpg_800k_v2.json` | staged / run | 只改变一种奖励设置 |
| `e4_slope{3,5,8}_fixed_v2.json` | fixed | 每级追加 20 万步，继承上一阶段模型 |
| `e5_{with,no}_flat_mix_fixed_v2.json` | fixed | 同父模型比较平地混合概率 0.5 和 0 |

分阶段配置使用 `reward_schedule` 的 `stage_b`、`stage_c`、`ramp`。第二轮平地取 160000、500000、20000。计步方式 `clock` 可选 `global`（全局）、`run`（本次启动）和 `curriculum`（首次上坡起连续计数）。`require_full_schedule=true` 检查训练预算能否覆盖最后一次切换后的完整批次。固定配置使用八项非负 `weights`，不与硬切换或禁用项混用。省略整个 `reward_schedule` 时保留原调度。

命令及验收顺序见[服务器说明](../README.md)。以下是保留的第一轮配置，旧 E2 不用于正式消融结论。

`train.py --config <json>` 读取这些文件，配置文件中的顶层字段作为 argparse 默认值，命令行参数会覆盖它们。`experiment` 仅用于记录实验编号；`ppo` 字段用于覆盖 PPO 超参数。E1 推荐使用 CPG 残差先验；E2/E4/E5 配置也保持 `cpg_residual=true`，保证动作语义与 E1 模型一致。E2 配置关闭早停以完成完整消融。

| 文件 | 实验 | 用途 |
|---|---|---|
| `e1_flat_cpg.json` | E1 | 推荐：CPG 残差 PPO 平地正式训练 |
| `e1_flat.json` | E1 | 纯 PPO 对照（实测会停在原地，保留作失败对照） |
| `e2_no_smooth.json` | E2-a | 去除平滑奖励项 |
| `e2_no_energy.json` | E2-b | 去除能耗奖励项 |
| `e2_hard_switch.json` | E2-c | 阶段权重硬切换 |
| `e4_slope3.json` | E4 | 3° 课程微调 |
| `e4_slope5.json` | E4 | 5° 课程微调 |
| `e4_slope8.json` | E4 | 8° 课程微调 |
| `e5_with_flat_mix.json` | E5 | 有平地混合采样的对照微调 |
| `e5_no_flat_mix.json` | E5 | 无平地混合采样的对照微调 |

E4/E5 都需要在命令中通过 `--resume` 指定上一级模型，例如：

```powershell
python train.py --config configs/e1_flat_cpg.json --seed 0 --run-dir runs/E1-flat-cpg-s0
python train.py --config configs/e4_slope3.json --resume runs/E1-flat-cpg-s0/model.zip --seed 0 --run-dir runs/E4-slope3-s0
python train.py --config configs/e4_slope5.json --resume runs/E4-slope3-s0/model.zip --seed 0 --run-dir runs/E4-slope5-s0
python train.py --config configs/e4_slope8.json --resume runs/E4-slope5-s0/model.zip --seed 0 --run-dir runs/E4-slope8-s0
```

也可直接使用 `python run_experiments.py --suite all --dry-run` 查看自动生成的完整命令。
