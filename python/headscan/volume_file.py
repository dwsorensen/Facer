"""Read the app's stored volume (<scan>/model/volume.bin, see ios/Fusion/MeshExtractor.swift).

Bytes: "FCRV", UInt32 header length, header JSON (dims, origin, voxel, trunc, up), then Apple
LZ4 (blocks "bv41" | raw size | packed size | data, ending "bv4$") of Int8 tsdf*127 followed by
UInt8 weight*4. Voxel index (i*ny + j)*nz + k, i.e. C order on (nx, ny, nz).
"""
from __future__ import annotations

import json
import struct

import numpy as np


def _apple_lz4(buf: bytes) -> bytes:
    import lz4.block

    # blocks may refer back into the previous 64 KiB of output
    out, p, hist = [], 0, b""
    while p < len(buf):
        tag = buf[p:p + 4]
        if tag == b"bv4$":
            break
        raw = struct.unpack_from("<I", buf, p + 4)[0]
        if tag == b"bv41":
            n = struct.unpack_from("<I", buf, p + 8)[0]
            out.append(lz4.block.decompress(buf[p + 12:p + 12 + n], uncompressed_size=raw, dict=hist))
            p += 12 + n
            hist = (hist + out[-1])[-65536:]
        elif tag == b"bv4-":
            out.append(buf[p + 8:p + 8 + raw])
            p += 8 + raw
            hist = (hist + out[-1])[-65536:]
        else:
            raise ValueError(f"unknown LZ4 block {tag!r}")
    return b"".join(out)


def read_volume(path):
    """-> (TSDFVolume, up) with tsdf/weight as float32 arrays."""
    from .tsdf import TSDFVolume

    if str(path).endswith(".npz"):     # written by scripts/reconstruct.py
        z = np.load(path)
        vol = TSDFVolume(z["origin"], float(z["voxel"]), z["tsdf"].shape, float(z["trunc"]))
        vol.tsdf, vol.weight = z["tsdf"].astype(np.float32), z["weight"].astype(np.float32)
        return vol, np.array(z["up"], float)
    data = open(path, "rb").read()
    assert data[:4] == b"FCRV", "not a Facer volume"
    hl = struct.unpack_from("<I", data, 4)[0]
    h = json.loads(data[8:8 + hl])
    raw = _apple_lz4(data[8 + hl:])
    dims = tuple(h["dims"])
    n = int(np.prod(dims))
    tsdf = (np.frombuffer(raw, np.int8, n, 0).astype(np.float32) / 127.0).reshape(dims)
    weight = (np.frombuffer(raw, np.uint8, n, n).astype(np.float32) / 4.0).reshape(dims)
    vol = TSDFVolume(h["origin"], h["voxel"], dims, h["trunc"])
    vol.tsdf, vol.weight = tsdf, weight
    return vol, np.array(h["up"], float)


def write_volume(path, vol, up):
    """Write the app's volume.bin format (so facerfuse --remesh and the app can mesh a Python
    volume). LZ4 as independent "bv41" blocks of 64 KiB, which Apple's decoder accepts."""
    import lz4.block

    t = np.clip(np.round(vol.tsdf * 127), -127, 127).astype(np.int8).ravel()
    w = np.clip(np.round(vol.weight * 4), 0, 255).astype(np.uint8).ravel()
    raw = t.tobytes() + w.tobytes()
    out = [b"FCRV"]
    h = json.dumps({"dims": [int(d) for d in vol.tsdf.shape], "origin": [float(x) for x in vol.origin],
                    "voxel": float(vol.voxel), "trunc": float(vol.trunc), "up": [float(x) for x in up]}).encode()
    out += [struct.pack("<I", len(h)), h]
    step = 1 << 16
    for p in range(0, len(raw), step):
        chunk = raw[p:p + step]
        c = lz4.block.compress(chunk, store_size=False)
        out += [b"bv41", struct.pack("<II", len(chunk), len(c)), c]
    out.append(b"bv4$")
    with open(path, "wb") as f:
        f.write(b"".join(out))
