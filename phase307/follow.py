"""Wait only for phase one's exit and launch phase two inside the same fixed budget."""
from pathlib import Path
import os, subprocess, time
p=Path('trial307')
deadline=int((p/'deadline').read_text())
while not (p/'exit1').exists() or not (p/'exit1').read_text().strip():
    assert deadline>time.time()+360
    time.sleep(5)
assert (p/'exit1').read_text().strip()=='0'
assert (p/'output/prepared.json').is_file()
assert not (p/'pid2').exists()
subprocess.run(['python3','-B',str(p/'run_stage.py'),'0'],check=True)
