"""One device, shared wall clock. Mode 0 fixes workload labels before any outcome."""
from device import HERE, Device, event
from partition import create

if __name__ == "__main__":
    mode = int((HERE / "mode").read_text())
    engine = Device()
    groups = create(engine)
    if mode == 1:
        from procedure import run
        run(engine, groups)
    else:
        assert mode == 0
    event("done", mode=mode)
