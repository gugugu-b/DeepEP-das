"""Capture the API of the installed extension, outside the source tree."""
import inspect
import json

import deep_ep

methods = ("__init__", "get_dispatch_layout", "dispatch", "combine",
           "low_latency_dispatch", "low_latency_combine", "get_dispatch_layout_out")
print(json.dumps({
    name: str(inspect.signature(getattr(deep_ep.Buffer, name)))
    for name in methods if hasattr(deep_ep.Buffer, name)
}, indent=2))
