#!/bin/bash
# Install a candidate for isolated benchmarks without replacing the system wheel.
set -euo pipefail
cd /work
name=${1:?candidate name}
[[ $name =~ ^[[:alnum:]_-]+$ ]]
sha256sum -c "wheels/$name/SHA256SUMS"
target="/work/candidates/$name"
test ! -e "$target"
python3 -m pip install --no-deps --no-index --target "$target" "wheels/$name/"*.whl
python3 - "$target" <<'PY'
from pathlib import Path
import hashlib, sys, zipfile
target = Path(sys.argv[1])
wheel, = (Path("wheels") / target.name).glob("*.whl")
ext, = (target / "deep_ep").glob("deep_ep_cpp*.so")
with zipfile.ZipFile(wheel) as z:
    expected = hashlib.sha256(z.read(str(ext.relative_to(target)))).hexdigest()
assert hashlib.sha256(ext.read_bytes()).hexdigest() == expected
(target / "ext.sha").write_text(expected + "\n")
print(wheel, expected)
PY
