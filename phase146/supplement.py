"""Encode neutral prompts on the same device and replay frozen weights on CPU."""
from forward import main
import subprocess
import os

if __name__=="__main__":
    main()
    subprocess.run(["python","-B","frozen.py"],cwd=os.path.dirname(os.path.abspath(__file__)),
                   check=True,env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
