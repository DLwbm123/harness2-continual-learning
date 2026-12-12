"""No data needed. Verify unbiasedness for every label and a nontrivial prior."""
from contrast import inverse_column
from material import plans


def verify(old,now):
    # Group eigenvalues and the exact conditional collision operator.
    def collision(i,j):
        if i==j:
            return 1.
        if old is None:
            return 6/76
        return 3/7 if old[i]==old[j] else 12/245
    n=77
    col=[inverse_column(old,now,i) for i in range(11)]
    expected=[[collision(i,j) for j in range(n)] for i in range(n)]
    q=[.6*(i==3)+.4*(i==64) for i in range(n)]
    highest=0
    for r,unit in enumerate(col):
        for i,d in enumerate(expected):
            highest=max(highest,abs(sum(a*b for a,b in zip(unit,d))-(now[i]==r)))
    # Test the inverse on all expected residuals, not just valid incidence columns.
    u,v=(3/7,12/245) if old else (6/76,6/76)
    g=old if old else [i//7 for i in range(77)]
    for j in range(n):
        z=[d[j]-sum(x*y for x,y in zip(d,q)) for d in expected]
        avg=sum(z)/n
        group=[sum(x for x,a in zip(z,g) if a==r)/7 for r in range(11)]
        for i in range(n):
            h=group[g[i]]
            value=q[i]+(z[i]-h)/(1-u)+(h-avg)/(1+6*u-7*v)+avg/7
            highest=max(highest,abs(value-(i==j)))
    assert highest<1.e-12
    print("maximum error",highest)


if __name__=="__main__":
    a,b=plans(1700,2)
    verify(None,a)
    verify(a,b)
