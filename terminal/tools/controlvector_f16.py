"""Rewrite a control-vector GGUF with its directions stored as F16 (IEEE half).

`strata-gc4` reads a control vector (`direction.<l>`, optional `direction2.<l>`) and stores it on
the device as F16 regardless of the file type; this tool makes the FILE compact too: half the
bytes of F32 with ~0.1% error (round-to-nearest-even), which is what the kernel applies anyway.

    python terminal/tools/controlvector_f16.py IN.gguf OUT.gguf

Metadata is copied verbatim. Every tensor must be F32 or F16 — anything else is refused, because
the engine would skip it silently. The output is reopened and checked tensor by tensor: names,
shapes, and values exactly equal to `np.asarray(input, dtype=f16)`.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile          # noqa: E402
from gguf_writer import GGUFWriter        # noqa: E402

ACCEPTED = ("F32", "F16")


def tensor_values(mm, g, t) -> np.ndarray:
    """The tensor as float32, from the mmapped data section."""
    n = t.expected_bytes()
    raw = mm[g.data_start + t.offset: g.data_start + t.offset + n]
    dt = "<f4" if t.type_name == "F32" else "<f2"
    return np.frombuffer(raw, dtype=dt).astype(np.float32)


def convert(src: pathlib.Path, dst: pathlib.Path) -> dict:
    g = GGUFFile(src)
    w = GGUFWriter()
    for k, v in g.metadata.items():
        w.add(k, v)

    with open(src, "rb") as fh:
        import mmap
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        for t in g.tensors:
            if t.type_name not in ACCEPTED:
                raise SystemExit(f"{t.name}: type {t.type_name}, need F32 or F16 (the engine "
                                 "would skip it)")
            values = tensor_values(mm, g, t)
            if values.size != t.elements:
                raise SystemExit(f"{t.name}: {values.size} values, shape says {t.elements()}")
            w.add_f16(t.name, values.reshape(t.shape) if len(t.shape) > 1 else values)
        mm.close()
    w.write(dst)
    return verify(src, dst)


def verify(src: pathlib.Path, dst: pathlib.Path) -> dict:
    """Reopen both files: same names/shapes/metadata, output values == input cast to f16."""
    a, b = GGUFFile(src), GGUFFile(dst)
    if a.metadata != b.metadata:
        lost = set(a.metadata) ^ set(b.metadata)
        raise SystemExit(f"metadata differs: {sorted(lost) or 'a value changed'}")
    if [t.name for t in a.tensors] != [t.name for t in b.tensors]:
        raise SystemExit("tensor names differ")
    with open(src, "rb") as fa, open(dst, "rb") as fb:
        import mmap
        ma = mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ)
        mb = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ)
        worst = 0.0
        for ta, tb in zip(a.tensors, b.tensors):
            if ta.shape != tb.shape or tb.type_name != "F16":
                raise SystemExit(f"{ta.name}: shape/type mismatch in the output")
            want = np.asarray(tensor_values(ma, a, ta), dtype="<f2")
            n = tb.expected_bytes()
            got = np.frombuffer(mb[b.data_start + tb.offset: b.data_start + tb.offset + n],
                                dtype="<f2")
            if not np.array_equal(want, got):
                raise SystemExit(f"{ta.name}: values differ from the F32->F16 cast")
            if ta.type_name == "F32":
                f32 = tensor_values(ma, a, ta)
                worst = max(worst, float(np.max(np.abs(f32 - got.astype(np.float32)))))
        ma.close()
        mb.close()
    return {"tensors": len(a.tensors), "src_bytes": src.stat().st_size,
            "dst_bytes": dst.stat().st_size, "max_abs_err": worst}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=pathlib.Path)
    ap.add_argument("dst", type=pathlib.Path)
    a = ap.parse_args()
    if a.src.resolve() == a.dst.resolve():
        raise SystemExit("refusing to overwrite the input; give a different output path")
    r = convert(a.src, a.dst)
    saved = 100.0 * (1 - r["dst_bytes"] / r["src_bytes"])
    print(f"{r['tensors']} tensors: {r['src_bytes'] / 1e6:.2f} MB -> {r['dst_bytes'] / 1e6:.2f} MB "
          f"(-{saved:.0f}%), max abs error vs F32 {r['max_abs_err']:.3e}; verified by reopening")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
