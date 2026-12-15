"""Re-use the same visual encoding as the secondary-service experiment."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'phase210'))
from figure import chart


if __name__=='__main__':
    values=json.loads((HERE/'recorded'/'summary.json').read_text())
    chart(values,[('持续冲突与同秩普通学习','D-P'),('持续冲突与原写入','D-UT'),
        ('保留残差参与后续学习','B-C'),('消除持续冲突的增量','D-B'),
        ('与只看学习前比较','D-I'),('与只看学习后比较','D-L'),
        ('与随机等行数比较','D-R'),('只在第七项投影','D7-B')],
        '新任务的弱反馈能否保护经验的长期贡献',
        'SGD 开发分区的首次服务　·　13 项操作，624 段新对话　·　128 条训练路径，三种初始化',
        '三步学习后沿实际输入投影。旧八项沿用 448 段。B 保持残差并让它参与训练，C 仅在预测时叠加。',HERE/'effects.png')
