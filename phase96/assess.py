from plan96 import HERE
from measure96 import analyze,save_or_check


if __name__=="__main__":
    save_or_check(HERE,lambda rows,cost:analyze(rows,cost,False))
