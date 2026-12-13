"""Four subjects. Model input, feedback and answer key stay separate."""
from pathlib import Path
from itertools import permutations
import random

HERE=Path(__file__).resolve().parent
DIR=HERE.parent/"runs"/"phase112"
REV="91c6572c454088bf71b679ad90aa8dffcd0d5868"
SUBJECTS=("Anatomy","Biochemistry","Dental","Pharmacology")
R,G,N,DEV,HOLD=8,4,128,192,64
BUDGETS=tuple(range(0,129,8))
ORDERS=tuple(permutations(range(G)))
ANCHORS=tuple(a+j for a,b in [(0,8),(8,32),(32,128)] for j in range(4,b-a,5))
ARMS=("frozen","harness","independent","current","fixed_pool","shuffled","local","local_zero")
MODES=("continuous","mixed","short")
def shuffle(n,seed):
    out=list(range(n))
    random.Random(seed).shuffle(out)
    return out

def prompt(row,rotation,extra=False):
    q,*c=row
    request=("Answer this single-best-answer exam question. Return only one letter (A, B, C or D)."
             if not extra else
             "Review the question as an examiner. Check for negations, compare each option with the "
             "question, eliminate distractors and resolve conflicts before selecting the best response. "
             "Return only the letter A, B, C or D.")
    return request+"\n"+q+"\n"+"\n".join(chr(65+i)+". "+c[(i+rotation)%4] for i in range(4))+"\nAnswer:"
