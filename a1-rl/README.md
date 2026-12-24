# A1 仿真控制 · 第三版实验入口

第三版工程使用 `-v2` 标识第二轮实验。旧 E2 仅作预实验，原先的 80 万步预算未覆盖能耗阶段。新版配置与输出目录独立，尚未完成正式训练。以下命令均从 `a1-rl/` 运行。依赖见下文的安装说明。

## 服务器检查（不会训练）

```bash
python -m unittest discover -s tests -v
python train.py --config configs/e1_flat_cpg_800k_v2.json --dry-run
python run_experiments.py --suite flat-v2 --seeds 0 1 2 --dry-run
python run_experiments.py --suite e4-v2 --through 8 --seeds 0 --dry-run
python run_experiments.py --suite e5-v2 --seeds 0 --dry-run
```

开始前核对 seed 0 的旧平地模型 `runs/E1-flat-cpg-s0/model.zip` 及同目录的 `config.json`。旧模型使用 NumPy 2 保存，若加载时报找不到 `numpy._core.numeric`，请检查当前 Python 环境中的 NumPy 版本。

### 只评估坡度，不更新模型参数

```bash
python run_experiments.py --suite diagnose-v2 --seeds 0 --angles 0 1 2 3 --eval-seed 200 --episodes 5
python run_experiments.py --suite diagnose-v2 --seeds 0 --episodes 20 --eval-seed 100
```

第一条用于调试。第二条让独立 CPG 与平地残差策略分别在 0°、1°、2°、3°、5°、8° 测试 20 回合，结果保存在 `reports/`。只测残差模型可用 `e3-v2`。固定模型诊断可以给 `evaluate.py` 传入 `--cpg-residual-scale 0` 和新的 `--out`，覆盖值只用于本次评估。

### 正式训练命令（运行后将使用 CPU 训练）

按阶段分别执行。先跑平地四组 seed 0，核对输出后再执行第二条。第二条复用已验证的 seed 0，训练其余两个种子并汇总。单独执行基线或消融可选 `e1-v2`、`e2-v2`。

```bash
python run_experiments.py --suite flat-v2 --seeds 0
python run_experiments.py --suite flat-v2 --seeds 0 1 2
```

坡度先做 49,152 步短试，再根据前进距离、姿态和摔倒原因决定是否启动正式 3° 训练。短试与正式实验独立。默认每个训练种子读取自己的 `runs/E1-flat-cpg-s<seed>/model.zip`，如需共享指定父模型可加 `--parent`，并注明只有微调种子不同。

```bash
python train.py --config configs/e4_slope3_fixed_v2.json --resume runs/E1-flat-cpg-s0/model.zip --steps 49152 --eval-every 16384 --seed 0 --run-dir runs/E4-debug-slope3-fixed-v2-s0
python evaluate.py --model runs/E4-debug-slope3-fixed-v2-s0/model.zip --slope 3 --episodes 10 --seed 200 --out reports/E4-debug-slope3-fixed-v2-s0
python run_experiments.py --suite e4-v2 --through 3 --seeds 0
python run_experiments.py --suite e4-v2 --through 5 --seeds 0
python run_experiments.py --suite e4-v2 --through 8 --seeds 0
python run_experiments.py --suite e5-v2 --seeds 0
```

E4 每级继承上一坡度模型，默认仅到 3°。E5 复用或补跑 E4 的 3° 混合组，再从同一父模型训练纯坡组。已完成训练会校验配置、代码哈希、模型、实际步数与父模型。评估目录缺失时仅补评估，有冲突或不完整的输出时停止并保留现场。修改配置或代码后需要新的实验目录。旧版 `--suite all` 不包含新版实验。

### 结果读取

| 文件 | 含义 |
| --- | --- |
| `config.json` | 生效的训练参数、父模型、起步计数、预期步数 |
| `weights.csv` | 权重更新后用于下一步的实际权重、全局及本次和课程步数 |
| `metrics.csv`、`validation.csv` | 每批加权平均奖励与定期验证。用 `python plot_metrics.py --run-dir <目录>` 绘图 |
| `completed.json` | 最终模型保存成功后写入，记录实际步数、训练和验证用时、模型校验值 |
| `startup.json`、`episodes.csv` | 重置与前五个控制周期、终止原因、最低高度、非足端触地连杆、动作变化 |
| `evaluation.json`、`summary.json` | 模型及评估设置、有效样本数与统计结果。CPG 对应文件以输出 CSV 名称为前缀 |

平地 `success` 仍是 20 秒未摔倒。新增 `flat_walk_success` 同时要求前进 ≥8 m、稳态速度精度 ≥80%，另看横向偏移判断直行。各摔倒原因可同时出现。动作变化取每个控制周期相邻向量差的平方和，再对时间平均。残差动作指标仅适用于残差策略，关节目标指标可跨策略比较。少于两步留空。跨种子汇总以每个模型的有效回合均值为单位计算样本标准差，只有一个种子时标准差留空。

## 当前结果（seed 0）

- E0 CPG 基线：20 回合成功率 0.95，速度精度约 0.835，详见 `reports/E0-eval-summary.json`。
- E1 纯 PPO（`runs/E1-flat-s0`）：失败，最终验证速度精度约 0.0005，策略停在原地。
- E1 CPG 残差 PPO（`runs/E1-flat-cpg-s0`）：在 5 万步验证达到精度 0.833、成功率 1.0，连续三次达标后于 15 万步早停；20 回合正式评估成功率 1.0、速度精度 0.820、平均距离 9.35 m、比能耗 11.75 J/(kg·m)。
- 平地模型直接测 3° 斜坡时 5 回合全部摔倒，建议先诊断再决定是否调整步态。

## 安装与运行

在项目目录 `a1-rl` 中使用 Conda。已有 `a1-rl` 环境时可跳过创建。

```powershell
conda env create -f environment.yml
conda activate a1-rl
python -m pip install "torch==2.6.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-rl.txt
python stand_test.py --seconds 30
python calibrate_pd.py
python -m unittest discover -s tests -v
```

查看站立画面可以运行 `python stand_test.py --gui --seconds 30`。默认使用无图形模式。结果写入 `reports/stand/` 和 `reports/pd_calibration.json`。可用 `--output` 或 `--out` 指定输出位置。

本机环境路径为 `E:\\Anaconda\\envs\\a1-rl`。也可以用 `conda run --no-capture-output -n a1-rl python stand_test.py` 运行。

绘图使用 Matplotlib。当前机器的 `a1-rl` 环境中 Matplotlib 3.11.2 与 NumPy 2.4.6 组合在 `canvas.draw()` / `savefig()` 时会异常退出，`requirements-rl.txt` 已固定 `matplotlib==3.10.6`。若已有环境仍然崩溃，请重装匹配版本，或临时使用 base 环境运行 `plot_metrics.py`：`E:\\Anaconda\\python.exe plot_metrics.py --run-dir <run_dir>`。

## 模型来源与处理

- 原始 URDF 来自 Unitree 的 `unitree_ros/robots/a1_description/urdf/a1.urdf`。来源、原始文件 SHA256 和许可证保存在 `assets/`。
- `tools/prepare_model.py` 从本地原始文件生成 `assets/a1.urdf`。移除无质量的 ROS 根节点，将可视网格替换为原有碰撞几何，并给四个缺少惯性数据的固定肩部连杆设置零质量。关节与已有惯性数据保留。
- 源文件中各连杆质量之和为 13.741 kg。方案里的 12 kg 属于标称值，后续能耗计算应使用实际模型质量。
- 模型不依赖外部网格。若项目路径含中文，加载时会将 URDF 临时复制到 ASCII 临时目录。若临时目录也含非 ASCII 字符，请将 `TEMP` 和 `TMP` 指向英文路径。

## 控制与标定

关节按 FR、FL、RR、RL 排列，每条腿依次为髋、大腿、小腿。每个物理步以 `Kp * (q_des - q) - Kd * qd` 计算力矩，并裁剪至 ±33.5 N·m。物理步长为 1/250 s。

默认站姿为每腿 `[0, 0.8, -1.5]` rad，默认增益为 `Kp=[40,50,60]`、`Kd=[0.8,1.0,1.2]`。站立测试记录基座高度、姿态、关节误差、硬限幅比例和足端接触数。标定脚本比较三组候选增益，并执行全关节同步 0.1 rad 阶跃。该测试会受到地面接触和机身运动影响，最终增益还需结合行走测试确定。

重新生成模型使用 `python tools/prepare_model.py`。

## 旧版命令参考（历史复现，请换用新输出目录）

先运行冒烟测试，再进行正式平地训练。以下命令均在 `a1-rl` 目录执行。

```powershell
python terrain.py --angle 5
python train.py --smoke --seed 0 --run-dir runs/smoke-local
python evaluate.py --model runs/smoke-local/model.zip --episodes 2 --slope 5
python record.py --model runs/smoke-local/model.zip --slope 5 --seconds 1 --out reports/smoke.mp4
python plot_metrics.py --run-dir runs/smoke-local
```

冒烟测试运行 4096 步，使用压缩的奖励调度，只验证流程。其模型通常还不会走路。输出目录必须是新目录，重复运行时请更换名称。

## 正式训练

推荐使用 CPG 残差 PPO（CPG 提供稳定步态先验，PPO 学习叠加残差）：

```powershell
python train.py --config configs/e1_flat_cpg.json --seed 0 --run-dir runs/E1-flat-cpg-s0
python evaluate.py --model runs/E1-flat-cpg-s0/model.zip --episodes 20 --seed 100
python plot_metrics.py --run-dir runs/E1-flat-cpg-s0
```

`configs/e1_flat.json` 是纯 PPO 对照（无 CPG 先验）。实测纯 PPO 会在平地停滞在静止姿态，因此正式实验推荐 `e1_flat_cpg.json`；该配置默认会在速度精度和成功率连续三次达标后早停。

训练按环境步数分阶段启用奖励。每次运行保存 `config.json`、`metrics.csv`、TensorBoard 日志和模型。正式训练默认每 5 万步评估 5 个回合，结果写入 `validation.csv`。平地连续三次验证的速度精度和成功率均达到 80% 时提前停止，可用 `--no-early-stop` 禁用。实际训练时间以本机吞吐量为准。Windows 并行环境使用独立进程，可先用 `--n-envs 1` 试跑。

平地模型学会行走后，依次微调。以下三个命令中的输出路径必须保持对应。

```powershell
python train.py --config configs/e4_slope3.json --resume runs/E1-flat-cpg-s0/model.zip --seed 0 --run-dir runs/E4-slope3-s0
python train.py --config configs/e4_slope5.json --resume runs/E4-slope3-s0/model.zip --seed 0 --run-dir runs/E4-slope5-s0
python train.py --config configs/e4_slope8.json --resume runs/E4-slope5-s0/model.zip --seed 0 --run-dir runs/E4-slope8-s0
python evaluate.py --model runs/E4-slope8-s0/model.zip --slope 8 --episodes 20 --seed 100
python evaluate.py --model runs/E4-slope8-s0/model.zip --slope 0 --episodes 20 --seed 100
python record.py --model runs/E4-slope8-s0/model.zip --slope 8 --seconds 10 --out reports/slope8.mp4
```

正式对照需另跑训练种子 1、2，并比较各模型结果。可用平地模型直接指定 `--slope 5` 或 `--slope 8` 评估零样本迁移。奖励消融、混合采样消融和 CPG 基线分别见下面几节。

## E0 CPG 传统控制基线

`baselines/cpg.py` 使用对角腿相位差为 π 的正弦 trot 步态，输出关节目标位置后复用同一套 PD、终止规则和评估指标，不训练策略。

```powershell
python baselines/cpg.py --eval --episodes 20 --seed 100 --out reports/E0-eval.csv
python baselines/cpg.py --tune --tune-episodes 3 --out reports/E0-eval.csv
python baselines/cpg.py --eval --episodes 20 --seed 100 --out reports/E0-eval.csv --video-out reports/vid_E0_flat.mp4
```

`--tune` 会评估 `slow`、`tracking`、`fast` 三组幅值/相位候选，把候选对比写入 `reports/E0-candidates.csv`，并选择综合得分最高的一组做正式评估。默认候选是 `tracking`。逐回合 CSV 默认写到 `reports/E0-eval.csv`，汇总 JSON 默认写到 `reports/E0-eval-summary.json`。

## E2 奖励消融

训练脚本支持三个消融开关，可以单独或组合使用；`configs/` 中已给出对应配置：

```powershell
python train.py --config configs/e2_no_smooth.json --seed 0 --run-dir runs/E2-no-smooth-s0
python train.py --config configs/e2_no_energy.json --seed 0 --run-dir runs/E2-no-energy-s0
python train.py --config configs/e2_hard_switch.json --seed 0 --run-dir runs/E2-hard-switch-s0
```

也可以不用配置文件：`--no-smooth` 去除平滑项，`--no-energy` 去除能耗项，`--hard-switch` 把阶段切换由线性 ramp 改为硬切换，`--disable-reward smooth|energy` 可重复指定。

## 配置文件与批量实验

`train.py` 新增 `--config <json>`，配置文件中的字段作为默认值，命令行参数优先。配置里还可用 `ppo` 覆盖 PPO 超参数；`configs/e1_flat_cpg.json` 是推荐的完整示例，`configs/e4_slope3.json` 等用于课程迁移。

`run_experiments.py` 可以查看或执行 E0–E5 的完整命令序列。建议先用 dry-run 检查路径：

```powershell
python run_experiments.py --suite all --dry-run
python run_experiments.py --suite e0 --seeds 0
python run_experiments.py --suite e1 --seeds 0
```

`--suite e3` 复用 E1 模型做零样本坡度评估；`--suite e4` 依次微调 3°、5°、8°；`--suite e5` 比较有/无平地混合采样的迁移后平地保持情况。正式实验前请确认 `runs/` 中的目标目录不存在。

## 指标与实现约定

- 观测为 45 维，动作 12 维。PPO 使用 SB3 的高斯策略和动作裁剪，环境按关节幅值缩放后交给 PD 控制。
- 前进速度沿坡面切向计算。高度和摔倒判定使用到坡面的法向距离。坡面角度可用 `terrain.py` 射线校验。
- 足端奖励使用离地净高度，能耗项使用关节机械功率绝对值之和。
- 速度跟踪项采用非负归一化形式 `max(0, 1 - |v_x-v_x*|/v_x*)`：站立为 0、达到目标为 1；配合生存项避免“站立不动”的负奖励抵消局部最优。
- 平地成功按方案定义为 1000 步未摔倒，是否真正行走还需查看速度误差。斜坡成功要求在 1200 步内前进 8 m 且未摔倒。
- 评估输出逐回合 CSV 和汇总 JSON。速度指标剔除起步 3 秒。过早结束的回合没有稳态速度数据，汇总中以 `n` 标注有效样本数。未前进时不计算单位距离能耗。
