"""Run the pinned, text-only retail stack. Replace model transport and registry only."""
import os
from pathlib import Path
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
os.environ["TAU2_DATA_DIR"] = str(SOURCE / "data")


def install(generate):
    # Skip the CLI / voice / benchmark registration side effects of package initializers.
    for namespace in ("tau2", "tau2.agent", "tau2.user", "tau2.agent.base"):
        mod = ModuleType(namespace)
        mod.__path__ = [str(SOURCE / "src" / Path(*namespace.split(".")))]
        sys.modules[namespace] = mod
    mod = ModuleType("tau2.utils.llm_utils")
    mod.generate = generate
    mod.get_cost = lambda messages: (0., 0.)
    sys.modules[mod.__name__] = mod
    import loguru
    loguru.logger.remove()
    from tau2.domains.retail.environment import get_environment

    class Registry:
        def get_env_constructor(self, domain):
            assert domain == "retail"
            return get_environment

    reg = ModuleType("tau2.registry")
    reg.registry = Registry()
    sys.modules[reg.__name__] = reg
    from tau2.agent.llm_agent import LLMAgent
    from tau2.user.user_simulator import UserSimulator
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
    return get_environment, LLMAgent, UserSimulator, Orchestrator, evaluate_simulation, EvaluationType
