#!/bin/bash
set -euo pipefail
cd /work
source ops/env.sh
test "$(cat /sys/module/bnxt_re/version)" = 235.2.117.0
python3 tests/topology.py
python3 tests/topology.py --map bnxt_re{0..7} > "$ROCSHMEM_TOPO_FILE_FORCE"
cat "$ROCSHMEM_TOPO_FILE_FORCE"
wheel_dir=${1:-wheels}
sha256sum -c "$wheel_dir/SHA256SUMS"
wheels=("$wheel_dir"/deep_ep-*.whl)
[[ ${#wheels[@]} == 1 ]]
python3 -m pip install --no-index --no-deps --force-reinstall "${wheels[0]}"
python3 - "${wheels[0]}" <<'PY'
import hashlib, pathlib, sys, zipfile
wheel = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(wheel) as z:
    ext, = [k for k in z.namelist() if k.endswith('.so') and 'deep_ep_cpp' in k]
    digest = hashlib.sha256(z.read(ext)).hexdigest()
    pathlib.Path('ext.sha').write_text(digest+'\n')
    print(ext, digest)
PY
python3 ops/api.py >api.new
python3 - <<'PYAPI'
import json
old, new = (json.load(open(f)) for f in ('api.orig','api.new'))
required = ['__init__','dispatch','combine','get_dispatch_layout','low_latency_dispatch','low_latency_combine']
for key in required:
    assert old[key] == new[key], key
assert 'get_dispatch_layout_out' in new
print("All six Buffer signatures match")
PYAPI
python3 - <<'PY'
import torch, deep_ep, vllm, vllm_hcu, aiter, flash_mla, hashlib, pathlib, importlib.metadata as m
p=pathlib.Path(deep_ep.deep_ep_cpp.__file__)
assert hashlib.sha256(p.read_bytes()).hexdigest()==pathlib.Path('ext.sha').read_text().strip()
print(p,torch.__version__,torch.cuda.device_count())
for pkg in ['deep_ep','vllm','vllm_hcu','aiter','flash_mla']:
    print(pkg,m.version(pkg))
for key in (b'BNXT_DB_ORDER',b'BNXT_SQ_IN_HOST',b'BNXT_RDMA_ATOMIC',b'tailhash'):
    assert key in p.read_bytes(), key
    print(key, True)
PY
