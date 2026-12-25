"""Rebuild the offline A1 training-curve reader from the published run files."""
import base64
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager
families = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "PingFang SC", "SimHei", "WenQuanYi Zen Hei") if f in families), None)
if not font:
    raise SystemExit("Install Noto Sans CJK or Microsoft YaHei before plotting.")

HERE = Path(__file__).resolve().parent
RUNS = (Path(sys.argv[1]) if len(sys.argv) > 1 else
        HERE.parent / "a1-rl" / "runs")
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": [font, "DejaVu Sans"], "font.size": 11,
                     "axes.unicode_minus": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.top": False,
                     "axes.edgecolor": "#aac1cb", "xtick.major.size": 0, "ytick.major.size": 0,
                     "text.color": "#16354b", "axes.titlecolor": "#16354b",
                     "xtick.color": "#496476", "ytick.color": "#496476"})
colors = ["#007c71", "#335fc1", "#c45023"]
groups = [("E1-flat","完整奖励"), ("E2-no-smooth","去平滑"), ("E2-no-energy","去能耗"),
          ("E2-hard-switch","硬切换")]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(title, sub, headings):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8), dpi=140)
    fig.subplots_adjust(left=.075, right=.97, bottom=.135, top=.795, hspace=.55, wspace=.22)
    fig.text(.045,.922,title, fontsize=22, weight="bold")
    fig.text(.047,.869,sub, fontsize=12,color="#496476")
    for ax, heading in zip(axes.flat,headings):
        ax.set_title(heading, loc="left", pad=10, weight="bold", fontsize=13)
        ax.grid(axis="y", color="#dbe5ed")
        ax.set_axisbelow(True)
    return fig, list(axes.flat)


def reward(r):
    return sum(float(v) for k,v in r.items() if k.startswith("reward_"))


def flat(group, label):
    fig, axes = prepare(f"平地训练  /  {label}", "横轴为累计环境步数（万步）    ·    每 5 万步验证 5 回合",
                        ["训练采样｜每步平均奖励", "验证｜速度精度",
                         "训练采样｜平均前进速度（米/秒）", "验证｜平地坚持 20 秒的回合比例"])
    lines = []
    for seed, color in enumerate(colors):
        run = RUNS / f"{group}-cpg-800k-v2-s{seed}"
        m, v = read(run/"metrics.csv"), read(run/"validation.csv")
        weights = read(run/"weights.csv")
        assert len(m)==49 and len(v)==16
        for ax, rows, value in zip(axes, [m,v,m,v], [reward,lambda r:float(r["speed_accuracy"]),
                                lambda r:float(r["mean_forward_speed"]),lambda r:float(r["success_rate"])]):
            line, = ax.plot([int(r["steps"])/1e4 for r in rows],[value(r) for r in rows],
                            color=color, marker="o" if rows is v else None, ms=3.3, lw=1.85,
                            label=f"种子 {seed}",alpha=.94)
        lines.append(line)
    fig.legend(handles=lines, loc="upper right", bbox_to_anchor=(.98,.97), ncol=3,frameon=False)
    for ax in axes:
        ax.set(xlim=(0,81), xticks=[0,10,20,30,40,50,60,70,80])
        for prev,row in zip(weights,weights[1:]):
            if row["stage"]!=prev["stage"]:
                ax.axvline(int(row["steps"])/1e4,ls=":",color="#8aa0ae",lw=1.5,zorder=0)
    axes[1].set(ylim=(-.35,1),yticks=[-.2,0,.2,.4,.6,.8,1])
    axes[1].axhline(.8,ls="--",lw=1,color="#5a7080")
    axes[2].axhline(.5,ls="--",lw=1,color="#5a7080")
    axes[2].set(ylim=(.1,.54))
    axes[3].set(ylim=(-.04,1.1))
    for i in [1,3]:
        axes[i].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if group=="E1-flat":
        axes[1].annotate("种子 1 在 40 万步后下滑",(.45*100,.675),xytext=(6,.28),
                         arrowprops={"arrowstyle":"->","color":colors[1]},color=colors[1])
        axes[3].text(40,.55,"三条线重合，均为 100%",ha="center",color="#496476")
    fig.text(.045,.045,"竖虚线标记奖励阶段切换。横虚线分别标记 80% 精度参考值和 0.5 米/秒目标速度。右下图只统计是否坚持满时长。",color="#496476")
    fig.savefig(OUT/f"learning-{group}.png")
    plt.close(fig)


def slope():
    fig,axes=prepare("课程微调  /  每阶段新增 49,152 步",
                     "横轴为本阶段内新增的环境步数    ·    每个验证点 5 回合    ·    右列仅测试当前坡度",
                     ["第一阶段 4.5°｜训练采样每步平均奖励","第一阶段 4.5°｜验证成功率",
                      "第二阶段 5°｜训练采样每步平均奖励","第二阶段 5°｜验证成功率"])
    for i,angle in enumerate(["4.5","5"]):
        run = RUNS/f"E4-course-41406-slope{angle}-s0"
        c=json.loads((run/"completed.json").read_text(encoding="utf-8"))
        start=c["global"]-c["run"]
        for j,rows in enumerate([read(run/"metrics.csv"),read(run/"validation.csv")]):
            ax=axes[2*i+j]
            x=[int(r["steps"])-start for r in rows]
            y=[float(r["success_rate"]) if j else reward(r) for r in rows]
            assert x==[16384,32768,49152]
            ax.plot(x,y,color=colors[i],marker="o",lw=2.5,ms=7)
            ax.set(xticks=x,xticklabels=[f"{v:,}" for v in x],xlim=(13000,52600))
            for step,val in zip(x,y):
                ax.annotate(f"{round(val*5)}/5" if j else f"{val:.3f}",(step,val),
                            xytext=(0,10),textcoords="offset points",ha="center",color=colors[i])
            if j:
                ax.set(ylim=(-.06,1.22),yticks=[0,.2,.4,.6,.8,1])
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            else:
                ax.set(ylim=(.9,1.25))
    fig.text(.045,.045,"训练时以 50% 概率抽取平地。验证时关闭混合采样。每阶段仅有 3 个点，不能据此断言已收敛。",color="#496476")
    fig.savefig(OUT/"learning-course.png")
    plt.close(fig)


if __name__=="__main__":
    for group,label in groups:
        flat(group,label)
    slope()
    tabs, panels = [], []
    for i,(key,label) in enumerate(groups+[("course","坡度微调")]):
        data=base64.b64encode((OUT/f"learning-{key}.png").read_bytes()).decode()
        tabs.append(f'<button onclick="selectPlot({i})">{label}</button>')
        panels.append(f'<img alt="{label}训练曲线" src="data:image/png;base64,{data}" {"hidden" if i else ""}>')
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>A1 训练曲线</title>
<style>body{max-width:1260px;margin:2vh auto;font:16px/1.6 system-ui;color:#16354b;background:#f4f7fa}
nav,p{padding:0 1em}button{padding:.55em 1em;color:inherit;border:none;background:white;margin:3px;cursor:pointer;border-radius:6px;font:inherit}
button[aria-pressed=true]{background:#006b62;color:white}img{width:100%;margin-top:12px}</style>
<nav>"""+''.join(tabs)+"</nav>"+''.join(panels)+"""
<p id="note"></p>
<script>function selectPlot(n){
document.querySelectorAll('img').forEach((e,i)=>e.hidden=i!==n);
document.querySelectorAll('button').forEach((e,i)=>e.setAttribute('aria-pressed',i===n));
document.getElementById('note').textContent=[
'完整奖励组的种子 1 在 40 万步时速度精度为 82.3%，60 万步时为 −0.65%。同期 5 个验证回合均未摔倒。',
'去平滑组在最终评估中的三种子平均速度精度为 77.18%。严格行走还须逐回合达到距离和速度要求。',
'去能耗组在最终评估中只有种子 0 达到部分严格行走要求，16/20 回合通过。',
'硬切换组的三个模型在最终评估中分别有 0、13、0 回合通过严格行走判定，每组 20 回合。',
'第二阶段的 5° 验证分别通过 0、3、5 回合。训练完成后在新的 50 个初始条件下全部通过，最小时间余量 0.12 秒。'][n]}
selectPlot(0)</script></html>"""
    (OUT/"training.html").write_text(html, encoding="utf-8", newline="\n")
