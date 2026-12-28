"""End-to-end synthetic controls for censoring, arm aliases and scene weighting. No model needed."""
from compare import ORDER, compare

def example(fail_second=False):
    groups=[]
    for role,scenes in [('A',range(4,24)),('B',range(16))]:
        for scene in scenes:
            rows=[]
            hist=[]
            # First state: continuous proposal wins, all the alternatives coincide.
            # Second state: the same proposal hurts and is vetoed; E and S equal U.
            # Third state: updating the table withdraws a harmful frozen action.
            for policy,op,verdict,delta in [
                ([0,0,0,1,0,0,1],[0,1],[0,0,1],1),
                ([0,0,0,1,0,0,0],[1,0],[0,0,-1],-1),
                ([0,0,1,0,0,1,0],[1,0],[0,1,0],-1)]:
                desc=[0,0,policy,op,verdict]
                hist.append([desc,1])
                a=[[3,int(delta<0),0,0],[3,int(delta>0),0,0]]
                b=[a[1],a[0]] if fail_second else a
                rows.append([desc,[a,b]])
            # Unequal scene sizes, all extra occurrences are duplicates of the veto.
            if scene%2:
                hist[1][1]+=1
                rows.append(rows[1])
            groups.append(dict(role=role,scene=scene,layout=scene+40*(role=='A'),
                               family=scene//4+2*(role=='B'),hist=hist,n=len(rows),
                               sampled=rows if role=='B' else []))
    return dict(order=ORDER,groups=groups)

def main():
    data=example()
    z=compare(data)
    assert z['pass_all'] and abs(z['three']['scores']['PK-PS']['mean']-(2/3+.5)/2)<1.e-12
    assert z['three']['detail']['K-S']['withdraw']['n']==16
    assert not compare(example(True))['pass_all']
    for g in data['groups']:
        if g['role']=='B':
            for _,streams in g['sampled']:
                for pair in streams:
                    pair[0][:]=[0,0.,0.,0.]
    z=compare(data)
    assert not z['pass_all'] and not z['gate']['censor']
    assert z['one']['scores']['PK-PS']['mean']>0
    print('paired synthetic controls passed')

if __name__=='__main__':main()
