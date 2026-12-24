# 实验配置文件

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
