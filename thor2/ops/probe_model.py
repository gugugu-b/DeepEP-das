"""Check support in the installed vLLM plugin before reserving 16 GPUs."""
import json
import sys
from pathlib import Path
from vllm.plugins import load_general_plugins
from vllm.model_executor.models import ModelRegistry
load_general_plugins()
if len(sys.argv) != 2:
    raise SystemExit("usage: python3 ops/probe_model.py MODEL_DIRECTORY")
path = Path(sys.argv[1])
arch = json.loads((path/'config.json').read_text())['architectures']
print('Requested', arch, flush=True)
print('Registered',sorted(k for k in ModelRegistry.get_supported_archs() if 'deepseek' in k.lower()),flush=True)
from vllm.engine.arg_utils import EngineArgs
config = EngineArgs(model=str(path), enable_expert_parallel=True,
                    all2all_backend="deepep_high_throughput",
                    max_model_len=4096).create_model_config()
print(ModelRegistry.inspect_model_cls(arch, model_config=config))
