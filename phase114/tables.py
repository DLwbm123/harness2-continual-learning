"""Generate paired tables with all fixed workflows, ablations and held-out diagnostics."""
from report import P,ARMS,item
import json

TITLE={"dialog0":"对话主组","dialog1":"对话复核",
       "paper_development":"论文顺序主评分","paper_replication":"论文顺序复核",
       "all_development":"三科全顺序主评分","all_replication":"三科全顺序复核",
       "four_development":"四科全顺序主评分","four_replication":"四科全顺序复核"}


def main():
    s=json.loads((P/"summary.json").read_text())
    out=["# 四分支逐项对照",
         "主评分和复核均为独立于学习的题。单位为百分比，变化与配对差为百分点。不同顺序共享同一批评分样本，不能当成新题。方括号为双侧 95% 重抽区间。新任务起点一列给出第 2 个及以后任务、接收该任务经验前的绝对分。最后两列为仅对非末任务计算的重复测量次数。"]
    experiments=[(title,s[key]) for key,title in TITLE.items()]
    for key,title in (("correction3_paper","审题位置干预，论文顺序"),("correction3_all","审题位置干预，三科全顺序"),("correction4_all","审题位置干预，四科全顺序")):
        if key in s:
            experiments += [(title+"，"+note,s[key][code]) for code,note in (("single","单一位置"),("balanced","轮换位置"))]
    out.extend(["## 补充检查中的位置干预","","|任务|轮换减原值，按题|按学习材料|改变动作数|","|---|---:|---:|---:|"])
    for key,title in (("correction3_paper","论文顺序"),("correction3_all","三科全排列"),("correction4_all","四科全排列")):
        if key not in s: continue
        r=s[key]
        low,high=r["history_interval"]
        out.append(f'|{title}|{item(r["effect"])}|[{low:+.2f}, {high:+.2f}]|{r["changed_actions"]} / {r["single"]["diagnosis"]["n"]}|')
    for title,g in experiments:
        a=g["arms"]
        out+=["## "+title,
              f'{g["flows"]} 条学习顺序，{g["tasks"]} 个任务，每任务 {g["per_task"]} 段对话或试题。',
              "|方案|新任务起点|刚学完|最终|Value 减本行|旧任务变化|对变错|错变对|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name in ARMS:
            r=a[name]
            comp=item(r["diff"]) if name!="Value" else "—"
            out.append(f'|{name}|{r["transfer"]:.2f}|{r["after"]:.2f}|{r["final"]:.2f}|{comp}|{item(r["retention"])}|{r["losses"]}|{r["gains"]}|')
        v=a["Both"]
        if "support_interval" in v:
            low,high=v["support_interval"]
            out+=["",f"固定评分题，按 8 组学习材料整组重抽，Value 减 Both 的 95% 区间为 [{low:+.2f}, {high:+.2f}] 点。"]
        c=g["diagnosis"]
        out+=["",f'Value 相对 Both 的顺序级胜、平、负为 {v["by_order"]}。以下把过去历史固定在 Value 实际到达的状态，当前只改一次动作。上表则为从头运行整条策略，两种差值含义不同。',"",
              "|这一次怎么写|估值分支选择次数|同起点的代理均值|同起点的留出表现|被选时相对两侧都写的留出差|",
              "|---|---:|---:|---:|---:|"]
        for j,nm in enumerate(ARMS[:4]):
            z=c["selected_by_action"][j]
            gap="—" if z["contrast"] is None else f'{z["contrast"]:+.2f}'
            out.append(f'|{nm}|{z["n"]}|{c["proxy_mean"][j]:.2f}|{c["paired_real"][j]:.2f}|{gap}|')
        out+=["",f'在 {c["n"]} 次决策中，{c["ties"]} 次当前代理最高分有并列，未来项改变了 {c["forecast_changed"]} 次当下选择。被选项的代理分严格高于 Both 共 {c["proxy_won"]} 次，其中留出分更低 {c["proxy_won_real_lost"]} 次。选中项减 Both 的平均代理差为 {c["chosen_vs_both_proxy"]:+.2f} 点，留出差为 {c["chosen_vs_both_real"]:+.2f} 点。',
              f'跨任务写入增量的 {c["lag_n"]} 次配对中，预测值、事后代理和下一任务留出增量的均值为 {c["lag_forecast"]:+.2f}、{c["lag_proxy"]:+.2f}、{c["lag_actual"]:+.2f} 点。预测的均方误差为 {c["lag_mse"]:.6f}，恒预测零为 {c["constant_zero_mse"]:.6f}，两者以 0–1 分数计算。']
    lines=[]
    for v in out:
        if v.startswith("#") or v.startswith("|") and lines and not lines[-1].startswith("|"):
            if lines and lines[-1]:lines.append("")
        lines.append(v)
        if v.startswith("#"):lines.append("")
    (P.parent/"TABLES.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
