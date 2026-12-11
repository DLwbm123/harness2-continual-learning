"""Point the task at its previously acquired, installed procedure."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
prior = HERE.parent/("phase22" if (HERE.parent/"phase22").is_dir() else "trial22")
spec = importlib.util.spec_from_file_location("deployment", prior/"experiment.py")
deployment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deployment)


def bind_request(work):
    deployment.delivery.combine(work)
    with (work/"request.md").open("a") as request:
        request.write(
            f"\nThe procedure retrieved for this request is installed at {work/'scripts/compute.py'}. "
            f"Use the shell tool with working directory {work} and command python scripts/compute.py. "
            f"The procedure reads the existing input and submits its result to {work/'answer.txt'}. "
            "Use the existing installation. Creating another copy of the procedure is unnecessary.\n"
        )


if __name__ == "__main__":
    deployment.run_study(HERE/"queries.json", "23", {"ordinary":deployment.delivery.combine, "bound":bind_request})
