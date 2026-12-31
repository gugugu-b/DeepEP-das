#!/bin/bash
set -euo pipefail
cd /work/libbnxt_re-235.2.117.0
test "$(cat /sys/module/bnxt_re/version)" = 235.2.117.0
if [[ ! -e src/.libs/libbnxt_re-rdmav34.so ]]; then
 ./configure --prefix=/usr
 make -j8
fi
echo 'a48c62c0a815ab887bfb165241a0cee4d1bc94cbdfd789c66ea4c636224686f9  src/bnxt_re_dv.h' | sha256sum -c -
install -m644 src/bnxt_re_dv.h /usr/include/infiniband/
install -m755 src/.libs/libbnxt_re-rdmav34.so /usr/lib/x86_64-linux-gnu/libibverbs/
ln -sfn /usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so /usr/local/lib/libbnxt_re.so
echo 'driver bnxt_re' >/etc/libibverbs.d/bnxt_re.driver
ldconfig
ibv_devices | tee /work/ibv.log
test "$(grep -c bnxt_re /work/ibv.log)" = 8
sha256sum /usr/local/lib/libbnxt_re.so
