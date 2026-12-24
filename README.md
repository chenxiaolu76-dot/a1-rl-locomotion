# 四足机器人 PPO 课程学习 · 平地—斜坡行走控制

> 实现进度见 [a1-rl/README.md](a1-rl/README.md)。目前已实现 A1 站立控制、Gymnasium 环境、PPO 训练、评估与视频导出，已完成冒烟测试。正式行走训练和 CPG 对比仍待完成。下文保留原方案约定。

基于 **PPO + 课程学习** 的四足机器人行走控制仿真项目：在 PyBullet 中用 Unitree A1 学习平地匀速直行（0.50 m/s），再通过坡度课程迁移到 0° → 3° → 5° → 8° 斜坡。

> 课程：《四足机器人控制》期末综合实践 · 2 人组
> 性质：**仅仿真**，未在真机上运行

---

## 当前状态

| 环节 | 状态 |
|---|---|
| 方案设计（状态/动作/奖励/课程/指标） | ✅ 定稿 |
| 实现路线拆解（本机前半段 / 换机后半段） | ✅ 定稿 |
| 仿真环境与训练代码 | ⬜ 待搭 |
| 平地 / 斜坡实验数据 | ⬜ 待跑 |
| 课程论文报告 | ⬜ 待写 |

详细设计见 [docs/方案设计.md](docs/方案设计.md)，施工顺序见 [实现思路.md](实现思路.md)。

---

## 核心设定

| 项 | 设定 |
|---|---|
| 仿真平台 | PyBullet（`DIRECT` 模式训练，GUI 仅录制） |
| 机器人 | Unitree A1，12 自由度，12 kg，关节峰值 33.5 N·m / 21 rad/s |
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

> 以下命令是本项目约定的接口，代码落地后按此实现。**代码与资产必须放在纯 ASCII 路径**（如 `D:\workspace\a1-rl`），中文路径会导致 PyBullet 报 `Error opening file`。

### 1. 环境

```bash
python -m venv .venv
pip install -r requirements.txt
```

锁定版本：`python 3.10` · `pybullet` · `gymnasium 1.4.0` · `stable-baselines3 2.9.2` · `torch 2.14.1+cpu` · `numpy` · `matplotlib` · `pandas` · `tensorboard` · `imageio[ffmpeg]`

### 2. 自检

```bash
python env/a1_env.py --selftest     # 观测 45 维、动作 12 维、三种地形加载、站立 30 s
python env/terrain.py --verify 5    # 射线反算实测坡度，校验名义 5°
```

### 3. 冒烟训练（无独显可跑，5 分钟级）

```bash
python train.py --smoke --config configs/e1_flat.json --seed 0
```

通过标准：跑通 + 存盘 + `evaluate.py` 能加载 + `record.py` 能出 mp4。

### 4. 正式训练与评估

```bash
python train.py --config configs/e1_flat.json --steps 4000000 --seed 0
python evaluate.py --model runs/E1-flat-s0/model.zip --episodes 20 --seed 0
python record.py --model runs/E1-flat-s0/model.zip --terrain slope --angle 5 --out reports/vid_E4_slope5.mp4
```

### 5. 传统控制基线（对照组）

```bash
python baselines/cpg.py --eval --out reports/E0-eval.csv
```

---

## 目录结构

```
a1-rl/
  assets/a1.urdf          # A1 模型（足端简化碰撞体）
  env/a1_env.py           # Gymnasium 环境：45 维观测 / 12 维动作
  env/terrain.py          # 平地 / 斜坡 / 台阶 + 坡度实测校验
  env/rewards.py          # 8 项分项奖励
  env/pd.py               # PD 力矩 + 硬限裁剪
  train.py                # 阶段调度 + 线性 ramp + PPO + early stop
  evaluate.py             # 6 类指标 + 力矩饱和率
  record.py               # mp4 录制
  baselines/cpg.py        # E0 正弦 trot 基线
  configs/                # 每实验一份 json
  runs/                   # 训练输出（不入版本库）
  reports/                # 指标表、图表、视频
  pd_table.json           # 标定后的 q_stand / z0 / PD 增益
  CHECKSUMS.txt           # 源码与模型哈希
```

文档与交付物（报告、图表、最终打包）放在课程目录侧，代码侧只放可运行工程。

---

## 方案要点

| 模块 | 要点 |
|---|---|
| 状态 45 维 | 线速度 3（机体系）+ 角速度 3 + **投影重力** 3 + 关节角 12 + 关节角速度 12 + 上一动作 12 |
| 动作 12 维 | `tanh` 后按关节缩放：髋 0.5 / 大腿 0.8 / 小腿 1.0 rad，与 `q_stand` 合成后限位 |
| PD | 髋 40/0.8、大腿 50/1.0、小腿 60/1.2（待标定），硬限 ±33.5 N·m，软限 20/20/25 N·m |
| 奖励 | 速度跟踪、生存、姿态、基座高度、足端摆动、能耗、平滑、摔倒终止（−100） |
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
4. 源码与模型写入 `CHECKSUMS.txt`，评测结果与代码版本绑定。
5. 路径纯 ASCII；版本锁定在 `requirements.txt`。

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [docs/方案设计.md](docs/方案设计.md) | 完整方案设计：状态/动作/奖励/课程/指标/实验/报告结构 |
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
