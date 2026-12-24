# A1 仿真控制 · 第一阶段

目前实现了 Unitree A1 模型加载、力矩 PD、站立与标定、Gymnasium 平地和斜坡环境、PPO 训练、评估、视频和曲线导出。CPG 基线和正式训练实验尚未完成。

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

## 模型来源与处理

- 原始 URDF 来自 Unitree 的 `unitree_ros/robots/a1_description/urdf/a1.urdf`。来源、原始文件 SHA256 和许可证保存在 `assets/`。
- `tools/prepare_model.py` 从本地原始文件生成 `assets/a1.urdf`。移除无质量的 ROS 根节点，将可视网格替换为原有碰撞几何，并给四个缺少惯性数据的固定肩部连杆设置零质量。关节与已有惯性数据保留。
- 源文件中各连杆质量之和为 13.741 kg。方案里的 12 kg 属于标称值，后续能耗计算应使用实际模型质量。
- 模型不依赖外部网格。若项目路径含中文，加载时会将 URDF 临时复制到 ASCII 临时目录。若临时目录也含非 ASCII 字符，请将 `TEMP` 和 `TMP` 指向英文路径。

## 控制与标定

关节按 FR、FL、RR、RL 排列，每条腿依次为髋、大腿、小腿。每个物理步以 `Kp * (q_des - q) - Kd * qd` 计算力矩，并裁剪至 ±33.5 N·m。物理步长为 1/250 s。

默认站姿为每腿 `[0, 0.8, -1.5]` rad，默认增益为 `Kp=[40,50,60]`、`Kd=[0.8,1.0,1.2]`。站立测试记录基座高度、姿态、关节误差、硬限幅比例和足端接触数。标定脚本比较三组候选增益，并执行全关节同步 0.1 rad 阶跃。该测试会受到地面接触和机身运动影响，最终增益还需结合行走测试确定。

重新生成模型使用 `python tools/prepare_model.py`。

## 下一步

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

```powershell
python train.py --steps 4000000 --n-envs 8 --seed 0 --run-dir runs/E1-flat-s0
python evaluate.py --model runs/E1-flat-s0/model.zip --episodes 20 --seed 100
python plot_metrics.py --run-dir runs/E1-flat-s0
```

训练按环境步数分阶段启用奖励。每次运行保存 `config.json`、`metrics.csv`、TensorBoard 日志和模型。正式训练默认每 5 万步评估 5 个回合，结果写入 `validation.csv`。平地连续三次验证的速度精度和成功率均达到 80% 时提前停止，可用 `--no-early-stop` 禁用。实际训练时间以本机吞吐量为准。Windows 并行环境使用独立进程，可先用 `--n-envs 1` 试跑。

平地模型学会行走后，依次微调。以下三个命令中的输出路径必须保持对应。

```powershell
python train.py --resume runs/E1-flat-s0/model.zip --slope 3 --flat-prob 0.5 --steps 200000 --seed 0 --run-dir runs/E4-slope3-s0
python train.py --resume runs/E4-slope3-s0/model.zip --slope 5 --flat-prob 0.5 --steps 200000 --seed 0 --run-dir runs/E4-slope5-s0
python train.py --resume runs/E4-slope5-s0/model.zip --slope 8 --flat-prob 0.5 --steps 200000 --seed 0 --run-dir runs/E4-slope8-s0
python evaluate.py --model runs/E4-slope8-s0/model.zip --slope 8 --episodes 20 --seed 100
python evaluate.py --model runs/E4-slope8-s0/model.zip --slope 0 --episodes 20 --seed 100
python record.py --model runs/E4-slope8-s0/model.zip --slope 8 --seconds 10 --out reports/slope8.mp4
```

正式对照需另跑训练种子 1、2，并比较各模型结果。可用平地模型直接指定 `--slope 5` 或 `--slope 8` 评估零样本迁移。传统 CPG 基线、奖励消融和混合采样消融仍需补做。

## 指标与实现约定

- 观测为 45 维，动作 12 维。PPO 使用 SB3 的高斯策略和动作裁剪，环境按关节幅值缩放后交给 PD 控制。
- 前进速度沿坡面切向计算。高度和摔倒判定使用到坡面的法向距离。坡面角度可用 `terrain.py` 射线校验。
- 足端奖励使用离地净高度，能耗项使用关节机械功率绝对值之和。
- 平地成功按方案定义为 1000 步未摔倒，是否真正行走还需查看速度误差。斜坡成功要求在 1200 步内前进 8 m 且未摔倒。
- 评估输出逐回合 CSV 和汇总 JSON。速度指标剔除起步 3 秒。过早结束的回合没有稳态速度数据，汇总中以 `n` 标注有效样本数。未前进时不计算单位距离能耗。
