#!/usr/bin/env python3
"""Report local RoCE v2 GIDs or format an explicit per-GPU BNXT assignment."""
import argparse
import ctypes as C
from ipaddress import IPv6Address
import os
from pathlib import Path
import re
import sys


def roce_entries(allowed):
    for name in allowed:
        port = Path('/sys/class/infiniband') / name / 'ports/1'
        if not (port / 'state').read_text().startswith('4:'):
            raise SystemExit(f'{name} port 1 is not ACTIVE')
        for entry in sorted((port / 'gids').iterdir(), key=lambda p: int(p.name)):
            idx = entry.name
            addr = IPv6Address(entry.read_text().strip())
            if addr.is_unspecified or addr.is_link_local:
                continue
            kind = (port / 'gid_attrs/types' / idx).read_text().strip()
            if 'RoCE v2' in kind:
                iface = (port / 'gid_attrs/ndevs' / idx).read_text().strip()
                yield name, iface, idx, kind, addr.ipv4_mapped or addr


def gids(allowed):
    for name, iface, idx, kind, addr in roce_entries(allowed):
        print(name, iface, f'index={idx}', kind, addr)


def dual_mapping(allowed, buses, order, entries, gid_index):
    if len(allowed) != 2 or len(set(allowed)) != 2:
        raise SystemExit('--dual-nic requires two distinct BNXT devices in ROCSHMEM_ALLOWED_IBV_DEVICES')
    if len(buses) != 8 or len(set(buses)) != 8:
        raise SystemExit('--dual-nic requires eight visible GPU PCI addresses')
    usable = {(nic, idx) for nic, _, idx, _, _ in entries}
    for name in allowed:
        if not any(nic == name for nic, _ in usable):
            raise SystemExit(f'{name} has no usable RoCE v2 GID on port 1')
        if gid_index is not None and (name, gid_index) not in usable:
            raise SystemExit(f'{name} has no usable RoCE v2 GID at index {gid_index}. Check python3 topology.py')
    # The selected rails follow user order. The third column follows libibverbs.
    return mapping(buses, order, [allowed[0]] * 4 + [allowed[1]] * 4)


def verbs_order(allowed):
    lib = C.CDLL('libibverbs.so.1')
    lib.ibv_get_device_list.argtypes = [C.POINTER(C.c_int)]
    lib.ibv_get_device_list.restype = C.POINTER(C.c_void_p)
    lib.ibv_get_device_name.argtypes = [C.c_void_p]
    lib.ibv_get_device_name.restype = C.c_char_p
    lib.ibv_free_device_list.argtypes = [C.POINTER(C.c_void_p)]
    lib.ibv_free_device_list.restype = None
    count = C.c_int()
    devices = lib.ibv_get_device_list(C.byref(count))
    if not devices:
        raise SystemExit('ibv_get_device_list failed')
    try:
        names = [lib.ibv_get_device_name(devices[i]).decode() for i in range(count.value)]
        return [name for name in names if name in allowed]
    finally:
        lib.ibv_free_device_list(devices)


def gpu_addresses():
    hip = C.CDLL('libamdhip64.so')
    count = C.c_int()
    if hip.hipGetDeviceCount(C.byref(count)) or count.value < 1:
        raise SystemExit('No HIP devices visible')
    buses = []
    for i in range(count.value):
        bus = C.create_string_buffer(64)
        if hip.hipDeviceGetPCIBusId(bus, len(bus), i):
            raise SystemExit(f'Cannot read PCI address for GPU {i}')
        buses.append(bus.value.decode())
    return buses


def mapping(buses, order, names):
    if len(buses) != len(names):
        raise SystemExit(f'Expected {len(buses)} NIC names, one per visible GPU')
    if set(names) - set(order):
        raise SystemExit(f'Unknown or excluded NICs: {sorted(set(names)-set(order))}')
    return [f'{bus} {name} {order.index(name)}' for bus, name in zip(buses, names)]


def nic_buses(allowed):
    """PCI bus address of each allowed BNXT device."""
    buses = {}
    for dev in sorted(Path('/sys/class/infiniband').glob('bnxt_re*')):
        if dev.name not in allowed:
            continue
        link = Path('/sys/class/infiniband') / dev.name / 'device'
        target = os.path.realpath(link)
        buses[dev.name] = os.path.basename(target)
    missing = [name for name in allowed if name not in buses]
    if missing:
        raise SystemExit(f'Cannot read PCI address for {missing}')
    return buses


def pci_chain(link):
    """Sysfs chain of a PCI device, from the root down to the device itself.

    The chain shows which upstream bridge a device hangs off, so two devices
    on the same switch share a chain prefix.
    """
    path = Path(os.path.realpath(link))
    chain = []
    current = path
    while current != current.parent:
        chain.append(current.name)
        current = current.parent
        if current.name == 'devices':
            break
    return list(reversed(chain))


def auto_mapping(allowed, buses, order):
    """Give each GPU the NIC with the deepest common PCIe ancestor.

    This mirrors rocSHMEM's own rule, but the PCIe tree on the reference
    machines does not reproduce the manually validated mapping (GPU 0/3 on
    the first NIC, GPU 1/2 on the second, GPU 4-7 on the third). Use it only
    as a starting point and verify the result against the cabling.
    """
    nic_chain, nic_bus = {}, {}
    for name in allowed:
        link = Path('/sys/class/infiniband') / name / 'device'
        if not link.exists():
            raise SystemExit(f'Cannot resolve PCI path for {name}')
        nic_chain[name] = pci_chain(link)
        nic_bus[name] = os.path.basename(os.path.realpath(link))

    def lca_depth(chain_a, chain_b):
        shared = 0
        for left, right in zip(chain_a, chain_b):
            if left != right:
                break
            shared += 1
        return shared

    def bus_distance(bus_a, bus_b):
        def parts(text):
            values = text.split(':')
            if len(values) < 3:
                return None
            try:
                return int(values[0], 16), int(values[1], 16), int(values[2].split('.')[0], 16)
            except ValueError:
                return None
        left, right = parts(bus_a), parts(bus_b)
        if left is None or right is None:
            return -1
        return (abs(left[0] - right[0]) * 1_000_000 +
                abs(left[1] - right[1]) * 1_000 + abs(left[2] - right[2]))

    names = []
    for gpu_bus in buses:
        gpu_path = None
        for card in sorted(Path('/sys/class/drm').glob('card[0-9]*')):
            device = card / 'device'
            if device.is_dir() and os.path.basename(os.path.realpath(device)) == gpu_bus:
                gpu_path = device
                break
        if gpu_path is None:
            raise SystemExit(f'Cannot resolve PCI path for GPU {gpu_bus}')
        gpu_chain = pci_chain(gpu_path)

        best = max(order, key=lambda nic: (lca_depth(gpu_chain, nic_chain[nic]),
                                           -bus_distance(gpu_bus, nic_bus[nic]),
                                           -order.index(nic)))
        names.append(best)
    return mapping(buses, order, names)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dual-nic', action='store_true',
                      help='assign visible GPUs 0-3 and 4-7 to the two NICs in allowlist order')
    mode.add_argument('--auto', action='store_true',
                      help='assign each visible GPU to the NIC with the deepest common PCIe ancestor')
    mode.add_argument('--map', metavar='NIC', nargs='+', help='BNXT names in visible GPU order')
    args = parser.parse_args()
    allowed = os.getenv('ROCSHMEM_ALLOWED_IBV_DEVICES', '').split(',')
    if not all(re.fullmatch(r'bnxt_re[0-9]+', name) for name in allowed):
        parser.error('Set ROCSHMEM_ALLOWED_IBV_DEVICES to a comma-separated BNXT allowlist')
    if args.map or args.dual_nic or args.auto:
        order = verbs_order(allowed)
        if set(order) != set(allowed):
            parser.error(f'Not all selected devices are visible, found {order}')
        print('Filtered verbs order:', ','.join(order), file=sys.stderr)
        if args.dual_nic:
            lines = dual_mapping(allowed, gpu_addresses(), order, roce_entries(allowed),
                                 os.getenv('ROCSHMEM_IB_GID_INDEX'))
        elif args.auto:
            lines = auto_mapping(allowed, gpu_addresses(), order)
        else:
            lines = mapping(gpu_addresses(), order, args.map)
        print(*lines, sep='\n')
    else:
        gids(allowed)
