"""Minimal binary PLY readers for the dead_wood delivery (numpy only, no downloaded code).

read_elements()  every element as a numpy structured array (memory-mapped by default)
read_trimesh()   x/y/z + red/green/blue vertices and triangle faces (uchar count + 3 int32)
"""
import numpy as np

_NP = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "char": "i1",
       "int8": "i1", "ushort": "u2", "short": "i2", "uint": "u4", "uint32": "u4", "int": "i4", "int32": "i4"}


def header(path):
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        lines = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            line = line.decode("ascii").strip()
            if line == "end_header":
                break
            lines.append(line)
        offset = f.tell()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"{path}: only binary_little_endian PLY is supported")
    elements = []
    for line in lines:
        parts = line.split()
        if parts[0] == "element":
            elements.append((parts[1], int(parts[2]), []))
        elif parts[0] == "property":
            elements[-1][2].append(parts[1:])
    return elements, offset


def read_elements(path, mmap=True):
    elements, offset = header(path)
    out = {}
    for name, count, props in elements:
        if props[0][0] == "list":
            if props[0][1:3] not in (["uchar", "int"], ["uchar", "int32"]):
                raise ValueError(f"{path}: unsupported list property {props[0]}")
            dtype = np.dtype([("n", "u1"), ("v", "<i4", (3,))])
        else:
            dtype = np.dtype([(p[1], "<" + _NP[p[0]]) for p in props])
        if mmap:
            out[name] = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(count,))
        else:
            out[name] = np.fromfile(path, dtype=dtype, count=count, offset=offset)
        offset += dtype.itemsize * count
    return out


def read_trimesh(path):
    d = read_elements(path, mmap=False)
    v, f = d["vertex"], d["face"]
    if not (f["n"] == 3).all():
        raise ValueError(f"{path}: only triangle faces are supported")
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8)
    return xyz, f["v"].astype(np.int64), rgb
