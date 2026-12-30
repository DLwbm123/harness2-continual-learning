"""Apply isolated source edits to a reviewed, private input in memory only.
Matching keys are checked exactly once. No environment, lookups or returns change.
"""
def extra(text):
    def replace(old,new):
        nonlocal text
        if text.count(old)!=1:raise ValueError('input revision mismatch at '+old)
        text=text.replace(old,new)
    replace('    mode,seed,U,sparse,lr,beta=a',
        """    variant,seed,U,sparse,lr,beta=a
    mode='full' if variant in ('uniform','random','once','last_snap','last_off','last_both') else variant
    actions=0
    reached=0""")
    replace('        C=g+1+',"""        if g==K-1:
            if variant in ('last_snap','last_both'):teach=snap
            if variant in ('last_off','last_both'):mode='full_nokl'
        C=g+1+""")
    replace('                    if guided:',"                    if guided and (variant!='once' or not dec):")
    replace('                        w=int(np.argmax(s))',
            """                        if variant=='random':s=rng_scores
                        w=int(np.argmax(s))""")
    replace('s=s+1e-6*r.random(C)','rng_scores=r.random(C);s=s+1e-6*rng_scores')
    replace('act=int((q.cumsum()>r.random()).argmax())',
            """q=np.full(A,1/A) if isb and variant=='uniform' else q
                            act=int((q.cumsum()>r.random()).argmax())""")
    replace('            if len(X): net.step(X,G,lr)',"""            actions+=len(Xe)
            if len(X): net.step(X,G,lr)
            if not all(np.isfinite(p).all() for p in net.p):raise ValueError('nonfinite parameters')""")
    replace('        upd.append(hit if hit else U)',"""        reached+=int(hit is not None)
        upd.append(hit if hit else U)""")
    replace('    return dict(final=final.mean(),',"""    return dict(actions=actions,reached=reached,pre_last=R[-2,-1],post_last=R[-1,-1],
                old_before=R[-2,:-1].mean(),old_after=R[-1,:-1].mean(),
                last_old_calls=N[:,:K-1].sum(),n_last=upd[-1],stage_mean=learned.tolist(),end=final.tolist(),
                final=final.mean(),""")
    compile(text,'input.py','exec')
    return text

def checks():
    arms=('kl','kl_base','gpi_kl','full','uniform','random','once','full_nokl','last_off','last_snap','last_both')
    return [dict(name=f'{int(sp)}_{name}_{seed}_{n}',job=[name,seed,n,sp,.003,.3])
          for n in (300,900) for seed in range(400,420 if n==300 else 408)
          for name in (arms if n==300 else ('kl','full')) for sp in ((True,False) if n==300 else (True,))]
