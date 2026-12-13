"""Report paired effects and the four-way head-to-head. No raw questions."""
from design import *
import json
import numpy as np

NAMES=("冻结原模型","只更新流程","每科独立学习","跨科迁移规则","固定四次均值","打乱回执","单独迁移规则","局部零系数")
LABELS=("开发评分","独立复核")
SPLITS=("development","confirmation")
ORDER=("同科连续","完全打散","至多 32 条一段")
KEYS=(("current_independent","迁移减独立"),("current_harness","迁移减只更新流程"),
      ("current_frozen","迁移减冻结"),("current_pool","迁移减固定均值"),
      ("current_null","迁移减打乱"),("local_rule","清空历史读出后迁移减独立"),
      ("early_rule","前四档迁移减独立"),("last_rule","128 条迁移减独立"),
      ("zero_rule","0 条迁移减独立"),("current_longer","三科减一科"),
      ("current_adjusted","扣起点后三科减一科"),("independent_adjusted","独立学习扣起点后三科减一科"),
      ("additional_gain","两种方法扣起点增量之差"),("volume_current","同量三科减一科"),
      ("volume_local","清空旧读出后同量三科减一科"),
      ("volume_interaction","同量增量在两种方法间的差"))
def val(x):
    return f"{x:.2f}"
def delta(x):
    return f"{x:+.2f}".replace("-","−")
def ci(bounds):
    return "["+", ".join(map(delta,bounds))+"]"
def block(h,rows):
    out=["|"+"|".join(h)+"|","|---"+"|---:"*(len(h)-1)+"|"]
    for row in rows:
        assert len(row)==len(h)
        out.append("|"+"|".join(map(str,row))+"|")
    return out+[""]

def build():
    t=json.loads((HERE/"recorded/summary.json").read_text())
    out=["# 四科轮换的配对分析","","[试验约定](README.md) · [核心判断](RESULTS.md) · [完整曲线](curves.csv) · [汇总](recorded/summary.json)","",
          "准确率按科目等权，单位为 %。下列差值均以百分点计。默认是同科连续，先学三科后再学最后一科，8–128 条的十六个准确率等权。两类 95% 区间分别在每科内重抽题、重抽学习样本组，保留全部对应轮转。",""]
    for tag,label in zip(SPLITS,LABELS):
        a=t[tag]["continuous"]
        out+=[f"## {label}","","### 全部学完的四科平均准确率，补充分析","",
              "每科 128 题。比较所有方法在流末的同一批四科评分题。差值为当前迁移方案减该行方法。此项未用于原先的通过判断。",""]
        rows=[]
        for method,v in a["endpoint"].items():
            diff=v["current_minus"]
            rows.append([NAMES[ARMS.index(method)],val(v["accuracy"]),delta(diff["mean"]),
                         ci(diff["item"]),ci(diff["support"]),*map(val,v["by_subject"])])
        out+=block(["方法","四科平均","差值","按题重抽","按学习组重抽","解剖","生化","口腔","药理"],rows)
        out+=["### 第四科各档表现",""]
        z=np.array(a["curves"])[3]
        out+=block(["方法","0 条","8 条","32 条","64 条","128 条","十六档均值","均值减起点"],
             [[name,*map(val,z[[0,1,4,8,16],i]),val(z[1:,i].mean()),delta(z[1:,i].mean()-z[0,i])] for i,name in enumerate(NAMES)])
        out+=["### 配对差值",""]
        ef=a["effects"]
        out+=block(["比较","均值","按题重抽","按学习样本组重抽"],
                   [[label2,delta(ef[k]["mean"]),ci(ef[k]["item"]),ci(ef[k]["support"])] for k,label2 in KEYS])
        out+=["### 每科的贡献",""]
        out+=block(["比较","解剖","生化","口腔","药理"],[[label2,*map(delta,ef[k]["subjects"])] for k,label2 in KEYS if k in ("current_independent","local_rule","additional_gain","volume_current")])
        out+=["### 旧科保持","","同一目标学习结束后到整条流结束。计数含同题在多个支持组和排列中的复测，最后所学科目不算旧科。",""]
        rows=[]
        for name,d in a["retention"].items():
            f=d["diff"]
            rows.append([NAMES[ARMS.index(name)],val(d["first"]),val(d["end"]),delta(f["mean"]),ci(f["item"]),ci(f["support"]),delta(d["earliest"]["mean"]),*d["flips"]])
        out+=block(["方法","刚学完","流末","变化","按题重抽","按学习组重抽","首科变化","对变错","错变对"],rows)
        out+=["### 经验长度与时序",""]
        rows=[]
        for mode,caption in zip(MODES,ORDER):
            b=t[tag][mode]
            for h,curve in enumerate(b["curves"]):
                scale=np.array(curve)[1:].mean(0)
                rows.append([caption,h,*map(val,scale[:5]),val(np.mean(b["route"][h]))])
        out+=block(["请求次序","已学科数","冻结","只更新流程","独立学习","跨科迁移","固定均值","调用当前读出 %"],rows)
        rows=[]
        for mode,caption in zip(MODES,ORDER):
            b=t[tag][mode]
            rows.append([caption,*[delta(b["effects"][k]["mean"]) for k in ["current_independent","additional_gain","volume_current"]],delta(b["retention"]["current"]["diff"]["mean"])])
        out+=block(["请求次序","迁移减独立","扣起点增量之差","同量三科减一科","旧科变化"],rows)
    out+=["## 训练流事后诊断","","四种比较都固定由原三个学习单元得到的同一组系数。每行按八次支持抽样和四个轮换目标平均，32 个单元之间有重叠。损失为四个选项平方误差之和，两次后续批次等权。负值有利，单位为原始损失。",""]
    check=t["audit"]["objective"]
    out+=block(["校准后在何处评价","弱反馈损失差","答案核对损失差","答案损失降低的单元","两种变化方向相同"],
     [[name,*[f"{x:+.5f}".replace("-","−") for x in check["mean"][i]],check["improved"][i][1],check["same_sign"][i]]
        for i,name in enumerate(("原三科拟合样本","原三科其他七组","未见第四科同组","未见第四科其他七组"))])
    out+=["固定四次均值与原模型不更新参数或流程。表中打乱回执仅打乱校准用的后继回执，保留内层学习用的候选集合。清空历史读出的对照在每个新学科的 0 条起点统一使用原始模型。",""]
    (HERE/"TABLES.md").write_text("\n".join(out).rstrip()+"\n")
if __name__=="__main__":build()
