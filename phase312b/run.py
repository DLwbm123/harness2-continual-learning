"""Two isolated inference processes, one at a time. Do not train or merge checkpoints."""
import os
from pathlib import Path
import subprocess
import time
slot=os.environ['SLOT']
key={'5':'B','7':'D'}[slot]
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
                  VLLM_USE_V1='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_HOST_IP='127.0.0.1',
                  VLLM_PORT=str(43370+int(slot)),TOKENIZERS_PARALLELISM='false')
for k,folder in [('VLLM_CACHE_ROOT','engine'),('VLLM_CONFIG_ROOT','cfg'),('TORCHINDUCTOR_CACHE_DIR','compiler'),
                 ('TRITON_CACHE_DIR','kernels'),('CUDA_CACHE_PATH','bin')]:
    path=Path('cache',slot,folder).resolve()
    path.mkdir(parents=True,exist_ok=True)
    os.environ[k]=str(path)
for i,source in enumerate(['numbers_eval.py','text_eval.py']):
    done=Path('output',key+str(i)+'.ok')
    if done.exists():continue
    print('session',key,i,flush=True)
    subprocess.run(['./runenv/bin/python','-B','-u',source],check=True)
    done.write_text(str(time.time()))
Path('output',slot+'.done').write_text(str(time.time()))
