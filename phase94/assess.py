from plan94 import HERE
from measure94 import analyze,save_or_check


if __name__=="__main__":
    save_or_check(HERE,lambda rows,cost:analyze(rows,cost,False))
