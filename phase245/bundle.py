"""Stage development inputs and the local-only subset of the simulator for offline transfer."""
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile
from prepare import R, SRC, partition


def stage():
    here = Path(__file__).resolve().parent
    partition()
    target = R / "pilot_only"
    target.mkdir(mode=0o700, exist_ok=False)
    common = target / "trial245"
    common.mkdir()
    for path in ("world.py", "guard.py", "start.sh"):
        copyfile(here / path, common / path)
    for n in (35, 64):
        dst = target / ("trial" + str(n))
        dst.mkdir()
        for path in (("engine.py", "adapter.py") if n == 35 else ("control.py",)):
            copyfile(here.parent / ("phase" + str(n)) / path, dst / path)
    names = {"__init__", "long_context", "gorilla_file_system", "math_api", "message_api", "posting_api",
             "ticket_api", "trading_bot", "travel_booking", "vehicle_control"}
    keep = {SRC + "func_source_code/" + name + ".py" for name in names}
    keep.add("bfcl_eval/constants/executable_backend_config.py")
    with ZipFile(R / "upstream.whl") as z:
        keep.update(f for f in z.namelist()
                    if f.startswith("bfcl_eval/data/multi_turn_func_doc/") and f.endswith(".json"))
        for path in sorted(keep):
            assert ".." not in Path(path).parts
            z.extract(path, common)
    order = json.loads((R / "development_order.json").read_text())[:2]
    dev = json.loads((R / "development.json").read_text())
    inputs = {key: dev[key] for ids in order for key in ids}
    assert len(inputs) == 16 and all(len(ids) == 8 for ids in order)
    for n, src in ((245, here / "archive"), (246, here)):
        dst = target / ("trial" + str(n))
        dst.mkdir(exist_ok=True)
        for path in ("model.py", "rollout.py"):
            source = here / "prototype" / path if n == 246 and path == "model.py" else src / path
            copyfile(source, dst / path)
        if n == 246:
            copyfile(here / "chat.py", dst / "chat.py")
        copyfile(src / "pilot.py", dst / "experiment.py")
        (dst / "inputs.json").write_text(json.dumps(inputs))
        (dst / "order.json").write_text(json.dumps(order))
    return target


if __name__ == "__main__":
    print(stage())
