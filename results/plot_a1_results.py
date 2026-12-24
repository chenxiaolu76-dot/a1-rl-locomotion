"""从仓库内的 CSV 重建报告图表，无需启动仿真。"""
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
families = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "PingFang SC", "SimHei", "WenQuanYi Zen Hei") if f in families), None)
if not font:
    raise SystemExit("Install Noto Sans CJK or Microsoft YaHei before plotting.")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
INK, GRAY, TEAL, BLUE, ORANGE = "#102D44", "#50667A", "#007C71", "#3363BE", "#BF501F"
plt.rcParams.update({
    "font.family": [font, "DejaVu Sans"],
    "font.size": 12, "text.color": INK, "axes.labelcolor": GRAY,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#B8C9D6",
    "axes.unicode_minus": False, "xtick.major.size": 0, "ytick.major.size": 0,
})


def load_tables():
    runs = ROOT.parent / "a1-rl" / "runs"
    tables = {}
    for pattern in ("*/validation.csv", "*/eval-*/episodes.csv"):
        for file in runs.glob(pattern):
            with file.open(encoding="utf-8-sig", newline="") as f:
                tables[file.relative_to(runs).as_posix()] = list(csv.DictReader(f))
    return tables


def episodes(run, terrain, start, count, slope):
    suffix = "-41407" if start == 500 else ""
    path = f"{run}/eval-{terrain}-seed{start}-n{count}{suffix}/episodes.csv"
    rows = sorted(tables[path], key=lambda r: int(r["seed"]))
    if [int(r["seed"]) for r in rows] != list(range(start, start+count)) or any(
            float(r["slope_deg"]) != slope for r in rows):
        raise ValueError(path)
    return rows


def canvas(title, subtitle):
    fig = plt.figure(figsize=(14, 8), dpi=160)
    fig.text(.058, .91, title, fontsize=23, weight="bold")
    fig.text(.06, .853, subtitle, fontsize=13, color=GRAY)
    return fig


def panel(fig, box, title, pad=12):
    ax = fig.add_axes(box)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=pad, color=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DEE7EE", linewidth=.85)
    return ax


def save(fig, name, note):
    fig.text(.06, .043, note, fontsize=11, color=GRAY)
    fig.savefig(OUT / (name + ".png"))
    plt.close(fig)


def export(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def retest():
    run = "E4-course-41406-slope5-s0"
    hill, flat = [episodes(run, f"slope{s}", 500, 50, s) for s in (5, 0)]
    seeds = list(range(500, 550))
    left = [round(24-float(r["duration_s"]), 4) for r in hill]
    speed = [100*float(r["speed_accuracy"]) for r in flat]
    passes = [int(r["flat_walk_success"]) for r in flat]
    if not all(r["outcome"] == "success" and float(r["distance_m"]) >= 8 for r in hill+flat):
        raise ValueError("复测距离或普通成功记录不一致")
    if passes != [int(x >= 80) for x in speed]:
        raise ValueError("平地严格判定不一致")
    export("41407-episodes.csv", [dict(r, margin_s=m) for r, m in zip(hill+flat, left+[""]*50)])
    fig = canvas("5° 全部按时到达，平地有 16 回合速度精度不足",
                 "作业 41407    /    固定 41406 第二阶段权重    /    每个点代表一个回合，两种地形各 50 回合")
    a = panel(fig, [.085, .2, .375, .51], "5°   到达 8 m 时的剩余时间（秒）", 29)
    b = panel(fig, [.57, .2, .38, .51], "平地   速度精度（%）", 29)
    for ax in (a, b):
        ax.set(xlim=(498, 551), xticks=[500,510,520,530,540,549])
        ax.set_xlabel("评估种子", labelpad=10)
    a.set(ylim=(0,.62), yticks=[0,.1,.2,.3,.4,.5,.6])
    a.axhline(mean(left), color=BLUE, ls="--")
    a.scatter(seeds, left, color=TEAL, s=41)
    i = left.index(min(left))
    a.scatter(seeds[i], left[i], color=ORANGE, s=60)
    a.annotate(f"种子 {seeds[i]}  ·  仅余 {left[i]:.2f} s", (seeds[i], left[i]),
               (525,.045), ha="center", color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE))
    b.set(ylim=(78,83), yticks=range(78,84))
    b.axhspan(78,80,color="#FFF2E9")
    b.axhline(80, color=ORANGE, ls="--")
    for passed, marker, color in [(1,"o",TEAL),(0,"X",ORANGE)]:
        pts = [(x,y) for x,y,p in zip(seeds,speed,passes) if p == passed]
        b.scatter(*zip(*pts), color=color, s=45, marker=marker)
    a.text(0,1.015,f"50/50 达标    ·    虚线为平均余量 {mean(left):.3f} s",transform=a.transAxes,color=BLUE,fontsize=11)
    b.text(0,1.015,f"{sum(passes)}/50 严格达标    ·    虚线为 80% 门槛",transform=b.transAxes,color=ORANGE,fontsize=11)
    save(fig, "41407-retest", "5° 时限为 24 秒。平地全部坚持 20 秒且前进至少 8 米，橙色叉号表示速度精度低于 80% 的回合。")


def comparison():
    runs = ["E4-debug-slope5-from-slope4-v2-s0", "E4-slope5-round2-from-41357-v2-s0",
            "E5-slope5-nomix-from-41357-v2-s0", "E4-course-41406-slope4.5-s0", "E4-course-41406-slope5-s0"]
    labels = ["父模型  41357", "直接练 5°  混合", "直接练 5°  纯坡", "阶段一  4.5°", "阶段二  4.5° → 5°"]
    fig = canvas("课程第二阶段通过全部 5° 测试，平地严格通过 10 次",
                 "同一批评估种子 300–319    /    每组 20 回合    /    三条微调路线均从 41357 出发")
    data = []
    for pos, slope in enumerate([5,0]):
        ax = panel(fig, [.22+.4*pos,.21,.345,.53], ["5°   爬坡结果","平地   严格行走结果"][pos])
        ax.grid(False)
        ax.set(xlim=(0,20), xticks=[0,5,10,15,20], ylim=(4.55,-.55))
        ax.set_yticks(range(5), labels if not pos else [""]*5)
        ax.tick_params(axis="y", pad=12)
        ax.set_xlabel("回合数", labelpad=6)
        for i, run in enumerate(runs):
            rows = episodes(run, f"slope{slope}", 300, 20, slope)
            ok = sum(int(r["success" if slope else "flat_walk_success"]) for r in rows)
            timeout = sum(r["outcome"]=="timeout" for r in rows)
            fall = sum(r["outcome"]=="fall" for r in rows)
            other = 20-ok-timeout-fall
            data.append(dict(run=run, slope_deg=slope, passed=ok, timeout=timeout,
                             fall=fall, flat_non_strict=other, steps_since_41357=[0,49152,49152,49152,98304][i]))
            x = 0
            for width, color, word in zip([ok,timeout,fall,other],[TEAL,"#946011",ORANGE,GRAY],
                                          ["达标","超时","摔倒","未达标"]):
                if width:
                    ax.barh(i,width,left=x,height=.62,color=color)
                    ax.text(x+width/2,i,f"{width} {word}" if width>=5 else str(width),
                            ha="center",va="center",color="white",weight="bold")
                    x += width
    export("course-comparison.csv", data)
    save(fig,"course-comparison","相对父模型，直接练 5° 的两组与阶段一各新增 49,152 步，阶段二累计新增 98,304 步。训练步数不同，无法单独估计课程顺序的贡献。")


def ablations():
    fig = canvas("平地训练后期，不同训练种子的速度精度出现分化",
                 "训练中验证    /    纵轴为速度精度（%），横轴为训练步数（万步）    /    灰色虚线为 80% 参考线")
    summary = []
    for i, (model, name) in enumerate([("E1-flat","完整奖励"),("E2-no-smooth","去平滑奖励"),
                                       ("E2-no-energy","去能耗奖励"),("E2-hard-switch","奖励硬切换")]):
        ax = panel(fig,[.085+.475*(i%2),.495-.36*(i//2),.39,.222],name)
        ax.set(xlim=(4,81),xticks=[5,20,40,60,80],ylim=(-35,100),yticks=[-20,0,40,80])
        ax.axhline(80,color=GRAY,ls="--",linewidth=1)
        for seed,color in enumerate([TEAL,BLUE,ORANGE]):
            run = f"{model}-cpg-800k-v2-s{seed}"
            rows = tables[run+"/validation.csv"]
            ax.plot([int(r["steps"])/10000 for r in rows],[float(r["speed_accuracy"])*100 for r in rows],
                    color=color, marker="o", ms=4, lw=2, label=f"训练种子 {seed}")
            test = episodes(run,"flat",100,20,0)
            summary.append(dict(run=run, train_seed=seed, episodes=20,
                                strict_pass=sum(int(r["flat_walk_success"]) for r in test),
                                speed_accuracy=mean(float(r["speed_accuracy"]) for r in test),
                                distance_m=mean(float(r["distance_m"]) for r in test)))
    fig.legend(*ax.get_legend_handles_labels(),loc="upper right", bbox_to_anchor=(.965,.821),ncol=3,frameon=False)
    export("flat-evaluation.csv",summary)
    save(fig,"flat-validation","每 5 万步记录一次验证。精度为负表示速度平均绝对误差超过目标速度 0.5 m/s。最终模型另用种子 100–119 评估，结果见记录 12。")


if __name__ == "__main__":
    tables = load_tables()
    OUT.mkdir(exist_ok=True)
    retest()
    comparison()
    ablations()
    print(OUT)
