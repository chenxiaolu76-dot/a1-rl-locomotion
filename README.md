# 四足机器人 PPO 课程学习 · 平地—斜坡行走控制

**最新实验**　[交接与回放](results/README.md) · [完整实验记录](results/实验结果记录.md) · [报告图表](results/figures/) · [模型清单](results/models.csv)

**训练曲线**　[平地奖励与验证](results/figures/learning-E1-flat.png) · [两阶段微调](results/figures/learning-course.png) · [交互页面](results/figures/training.html)（下载后用浏览器打开）

Unitree A1 在 PyBullet 中通过 CPG、PPO 残差策略和 PD 控制完成平地行走与坡度迁移。项目仅在仿真中验证。

| 实验 | 主要结果 |
| --- | --- |
| 平地奖励消融 | 4 组 × 3 个训练种子 × 20 回合。240 回合均未摔倒，69 回合通过严格行走判定 |
| 零样本迁移 | 新版 E1 种子 0 在 3.5° 通过 20/20，4° 摔倒 20/20 |
| 4.5° → 5° 课程 | 每阶段新增 49,152 步。相同评估种子下，5° 从 3/20 提升至 20/20 |
| 冻结最终模型复测 | 新种子下 5° 通过 50/50，平均用时 23.656 秒，最少剩 0.12 秒。平地严格通过 34/50 |
| [平地 → 上坡 → 平台](results/实验结果记录.md#r17) | 5° 坡段两阶段模型各通过 20/20，8° 坡段第二阶段模型摔倒 20/20 |

![最终模型复测](results/figures/41407-retest.png)

坡地结果来自训练种子 0 的一条训练路径。平地严格行走要求 20 秒未摔、前进至少 8 米且速度精度达到 80%。恒定坡度以 24 秒内沿坡前进 8 米且未摔为准。连续地形仅中间 4 米水平距离为上坡，单独统计。尚未进行 8° 课程训练。

## 原方案与实现参考

以下保留最初的任务规划、预算和命令示例。实际步数、坡度、模型选择及结果以[实验记录](results/实验结果记录.md)为准。已有成果可以直接使用，重新训练前请指定新的输出目录。代码说明见 [a1-rl/README.md](a1-rl/README.md)。

详细设计见 [方案设计.md](方案设计.md)，施工顺序见 [实现思路.md](实现思路.md)。

---

## 核心设定

| 项 | 设定 |
|---|---|
| 仿真平台 | PyBullet（`DIRECT` 模式训练，GUI 仅录制） |
| 机器人 | Unitree A1，12 自由度，标称 12 kg（URDF 实际质量 13.741 kg），关节峰值 33.5 N·m / 21 rad/s |
| 算法 | PPO（Stable-Baselines3，`MlpPolicy` 256×256） |
| 控制架构 | 高层 PPO 输出 12 维关节目标偏移 → 低层 PD 转力矩 → 力矩裁剪 |
| 控制频率 | 策略 50 Hz（0.02 s）；物理步长 1/250 s，每周期 5 子步 |
| 状态 / 动作 | 45 维 / 12 维 |
| 主任务 | 平地直行，\(v_x^* = 0.50\ \mathrm{m/s}\) |
| 进阶任务 | 课程学习迁移至 0° / 3° / 5° / 8° 斜坡（10° 可选） |
| 规模 | 平地 400 万步；课程迁移 60 万步 |
| 评估 | 20 episodes × 3 seeds，报均值 ± 标准差 |

---

## 系统架构

```mermaid
graph LR
    S["45 维状态<br/>（机体系）"] --> P["PPO<br/>MLP 256×256"]
    P --> A["12 维动作<br/>Δq ∈ [-1,1]"]
    A --> Q["q_des = q_stand + k·Δq"]
    Q --> PD["PD：τ = Kp(q_des-q) - Kd q̇"]
    PD --> C["裁剪 ±33.5 N·m"]
    C --> SIM["PyBullet<br/>dt=1/250 × 5"]
    SIM --> S
    classDef box fill:#ffffff,stroke:#000000,stroke-width:2px,color:#000000;
    class S,P,A,Q,PD,C,SIM box;
```

---

## 快速开始

> 以下命令均在 `a1-rl/` 目录下执行。当前环境使用 Conda（`a1-rl` 环境）；代码与资产建议放在纯 ASCII 路径，含中文路径时 URDF 会临时复制到 ASCII 临时目录后再加载。

### 1. 环境

```powershell
conda env create -f environment.yml
conda activate a1-rl
python -m pip install "torch==2.6.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-rl.txt
```

本机实测版本：Python 3.11.18 · PyBullet 3.2.5 · Gymnasium 1.1.1 · Stable-Baselines3 2.6.0 · Torch 2.6.0+cpu · NumPy 2.4.6。绘图依赖与版本兼容性见 [a1-rl/README.md](a1-rl/README.md)。

### 2. 自检

```powershell
python -m unittest discover -s tests -v
python terrain.py --angle 5    # 射线反算实测坡度，校验名义 5°
python stand_test.py --seconds 30
```

### 3. 冒烟训练（无独显可跑，分钟级）

```powershell
python train.py --smoke --seed 0 --run-dir runs/smoke-local
```

通过标准：跑通 + 存盘 + `evaluate.py` 能加载 + `record.py` 能出 mp4。

### 4. 正式训练与评估

```powershell
python train.py --config configs/e1_flat_cpg.json --seed 0 --run-dir runs/E1-flat-cpg-s0
python evaluate.py --model runs/E1-flat-cpg-s0/model.zip --episodes 20 --seed 100
python record.py --model runs/E1-flat-cpg-s0/model.zip --slope 5 --seconds 10 --out reports/vid_E1_flat.mp4
```

### 5. 传统控制基线（对照组）

```powershell
python baselines/cpg.py --eval --episodes 20 --seed 100 --out reports/E0-eval.csv
python baselines/cpg.py --tune --tune-episodes 3 --out reports/E0-eval.csv
```

### 6. 奖励消融、课程迁移与批量入口

```powershell
python train.py --config configs/e2_no_smooth.json --seed 0 --run-dir runs/E2-no-smooth-s0
python train.py --config configs/e2_no_energy.json --seed 0 --run-dir runs/E2-no-energy-s0
python train.py --config configs/e2_hard_switch.json --seed 0 --run-dir runs/E2-hard-switch-s0
python run_experiments.py --suite all --dry-run
```

E3 零样本坡度评估、E4 课程迁移和 E5 混合采样对照的完整命令由 `run_experiments.py` 生成，也可直接参考 [a1-rl/README.md](a1-rl/README.md)。

---

## 目录结构

```
a1-rl/
  assets/a1.urdf          # A1 模型（足端简化碰撞体）
  a1_env.py               # Gymnasium 环境：45 维观测 / 12 维动作
  a1_robot.py             # URDF 加载、PD 力矩、硬限裁剪
  terrain.py              # 平地 / 斜坡 + 坡度实测校验
  rewards.py              # 8 项分项奖励与阶段权重
  train.py                # 阶段调度 + 线性 ramp + PPO + early stop
  evaluate.py             # 6 类指标 + 力矩饱和率
  record.py               # mp4 录制
  baselines/cpg.py        # E0 正弦 trot 基线
  configs/                # E1/E2/E4/E5 实验 json
  run_experiments.py      # E0–E5 批量命令入口（支持 --dry-run）
  runs/                   # 训练输出（不入版本库）
  reports/                # 指标表、图表、视频
  reports/pd_calibration.json  # 标定结果
```

文档与交付物（报告、图表、最终打包）放在课程目录侧，代码侧只放可运行工程。

---

## 方案要点

| 模块 | 要点 |
|---|---|
| 状态 45 维 | 线速度 3（机体系）+ 角速度 3 + **投影重力** 3 + 关节角 12 + 关节角速度 12 + 上一动作 12 |
| 动作 12 维 | 高斯策略输出裁剪到 `[-1,1]` 后按关节缩放：髋 0.5 / 大腿 0.8 / 小腿 1.0 rad，与 `q_stand` 合成后限位 |
| PD | 髋 40/0.8、大腿 50/1.0、小腿 60/1.2（标定结果见 `reports/pd_calibration.json`），硬限 ±33.5 N·m，软限 20/20/25 N·m |
| 奖励 | 非负归一化速度跟踪、生存、姿态、基座高度、足端摆动、能耗、平滑、摔倒终止（−100） |
| 分阶段 | A（0–80 万步）走起来 → B（80–250 万）走稳 → C（250–400 万）经济性；权重 10 万步**线性 ramp** |
| 课程 | 0° → 3° → 5° → 8°；每级 20 万步；**平地 50% + 当前坡度 50% 混合采样**防遗忘 |
| 任务定义 | 平地 1000 步不摔；斜坡走完 **8 m** 且不摔（1200 步上限） |

---

## 实验计划

| 编号 | 内容 | 规模 | 目的 |
|---|---|---|---|
| E0 | CPG 正弦步态 + PD 传统控制基线 | 无训练 | 对比传统控制与强化学习 |
| E1 | 平地训练 A→B→C | 400 万步 | 主结果、训练曲线 |
| E2 | 奖励消融（去平滑 / 去能耗 / 硬切换 vs ramp） | 3 × 80 万步 | 支撑分阶段启用理由 |
| E3 | 平地策略零样本测 5°/8° | 仅评估 | 课程学习基线 |
| E4 | 课程迁移 0→3→5→8 | 60 万步 | 迁移后成功率、视频 |
| E5 | 迁移前后 + 混合采样消融 | 20 万步 + 评估 | 量化「是否遗忘平地」 |
| E6 | 坡度感知 1 维消融（可选） | 20 万步 | 本体状态是否足够 |

E0、E2–E5 的代码、配置和批量命令入口已补齐；正式训练数据仍需运行后回填。E6 为可选扩展，暂未实现。

---

## 评价指标

| 指标 | 定义 |
|---|---|
| 速度跟踪精度 | \(1 - \mathrm{MAE}(v_x, v_x^*)/v_x^*\)，**取稳态段**（起步 3 s 后） |
| 成功率 | 达成任务定义（平地 1000 步 / 斜坡 8 m）且未摔倒 |
| 姿态稳定性 | 评估段 \(\max|\mathrm{roll}|\)、\(\max|\mathrm{pitch}|\) 与 RMS |
| 比能耗 | \(e = \frac{1}{md}\sum_t\sum_i|\tau_i\dot q_i|\Delta t\)，单位 J/(kg·m) |
| 侧向漂移 | 评估段 \(\max|y|\) 与 \(\mathrm{RMS}(y)\) |
| 收敛效率 | 达到跟踪精度 ≥ 80% 所需步数与墙钟耗时 |
| 力矩饱和率 | \(|\tau| \ge\) 软限 的时间占比，按关节类型统计 |

---

## 复现约定

1. **seed 固定为 0/1/2**，三个 seed 都跑；单模型重复评估不算三个 seed。
2. 每次实验独立目录 `runs/<实验编号>-<内容>-s<seed>/`，内含 `config.json` + TensorBoard + 模型 + `eval.csv`。
3. 所有 run（含失败、中断）都保留，不删除。
4. 源码哈希与版本信息写入每次训练的 `config.json`，评测结果与代码版本绑定。
5. 代码与资产建议放在纯 ASCII 路径；版本锁定见 `a1-rl/environment.yml` 与 `a1-rl/requirements-rl.txt`。

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [方案设计.md](方案设计.md) | 完整方案设计：状态/动作/奖励/课程/指标/实验/报告结构 |
| [实现思路.md](实现思路.md) | 施工路线：本机前半段 / 换机后半段，逐项标注是否需独显 |

---

## 分工

| 成员 | 主责 |
|---|---|
| A（组长） | 仿真环境、URDF 与碰撞简化、PD 标定、地形与课程调度、CPG 基线 |
| B | 训练脚本与超参、评估指标流水线、图表与视频、报告排版 |
| 共同 | 报告撰写（各半）、结果交叉复核、答辩准备 |

---

## 参考与声明

- 机器人参数：宇树 A1 官方技术规格（12 kg、12 DoF、33.5 N·m、21 rad/s）。
- 算法：PPO（Schulman et al., 2017）；实现：Stable-Baselines3；仿真：PyBullet。
- 外部对照基线：课程提供的 Go2 台阶攀爬教学套件（Isaac Lab，含 20/25 cm 台阶参考评测矩阵），**仅作领域现状与难度参照引用，本项目实验数据全部自采**。
- 场景、模型、算法配置、奖励与课程设计均为本项目自行实现；引用他人结果处均标注出处。
- 仅仿真验证，未做真机部署；sim-to-real 仅作展望讨论。
