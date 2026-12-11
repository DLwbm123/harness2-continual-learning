"""Acquire executable path proposals from current-format documentation."""
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPLOYED = (HERE.parent / "trial03").is_dir()
sys.path.insert(0, str(HERE.parent / ("trial03" if DEPLOYED else "phase3")))
import run as base

sys.path.insert(0, str(HERE.parent / ("trial12" if DEPLOYED else "phase12")))
if DEPLOYED:
    import importlib.util
    spec = importlib.util.spec_from_file_location("format_source", HERE.parent / "trial12/run.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
else:
    import replay as source

STREAM = [(53, 2), (54, 4), (52, 7), (53, 8)]


def instruction(bindings, family, version):
    fields = [
        ("Amt", "entry amount, with currency attribute Ccy"),
        ("AcctSvcrRef", "account servicing reference"),
        ("CdtDbtInd", "entry credit or debit indicator"),
        (bindings["Sts"], "entry booking status code"),
    ]
    documentation = "\n".join(f"  {path}  {description}" for path, description in fields)
    return (f"Documentation for camt.{family:03}.001.{version:02}. Ntry is the entry node. "
            "Paths below are relative to it. A slash descends one level; @ selects an XML attribute.\n"
            + documentation + "\nWrite the reader binding for computing booked net amount by currency. "
            "Return only a JSON object with four string values. Keys are amount, currency, direction, status. "
            "Each value must be an XML path relative to Ntry. Use Tag/@Attribute for an attribute.")


def main():
    with zipfile.ZipFile(sys.argv[2]) as wheel:
        for seed in range(3):
            for step, (f, v) in enumerate(STREAM):
                bindings = source.schema(wheel, f, v)
                prompt = instruction(bindings, f, v)
                base.ask(base.ROOT / f"{seed}-{step}.json", prompt, 67000 + 31*seed + step)
            print("stream", seed, flush=True)


if __name__ == "__main__":
    main()
