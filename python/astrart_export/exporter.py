import json, operator, struct, zlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.fx.passes.shape_prop import ShapeProp


class Writer:
    def __init__(self):
        self.g = dict(version=1, tensors=[], nodes=[], inputs=[], outputs=[])
        self.weights = {}
        self.strided = set()

    def tensor(self, name, shape, kind="activation"):
        if not 1 <= len(shape) <= 4 or min(shape) < 1:
            raise ValueError(f"invalid shape for {name}")
        ts = self.g["tensors"]
        ts.append(
            dict(id=len(ts), name=name, shape=list(shape), dtype="f32", kind=kind)
        )
        return len(ts) - 1

    def weight(self, name, value):
        if value.dtype != torch.float32:
            raise TypeError(name)
        i = self.tensor(name, value.shape, "weight")
        self.weights[i] = (
            value.detach()
            .cpu()
            .contiguous()
            .numpy()
            .astype("<f4", copy=False)
            .tobytes()
        )
        return i

    def shape(self, i):
        return self.g["tensors"][i]["shape"]

    def emit(self, op, inputs, shape, **attrs):
        if op not in ("Transpose", "MatMul", "Contiguous"):
            inputs = [
                self.emit("Contiguous", [i], self.shape(i)) if i in self.strided else i
                for i in inputs
            ]
        nodes = self.g["nodes"]
        if "shape_attr" in attrs:
            attrs["shape"] = attrs.pop("shape_attr")
        out = self.tensor(f"t{len(nodes)}", shape)
        nodes.append(
            {"id": len(nodes), "op": op, "in": inputs, "out": [out], "attrs": attrs}
        )
        return out

    def lower(self, node, gm, ids):
        if node.op == "output":
            outs = node.args[0]
            for value in outs if isinstance(outs, (list, tuple)) else [outs]:
                i = ids[value]
                if self.g["tensors"][i]["kind"] != "activation" or self.g["nodes"][
                    next(j for j, n in enumerate(self.g["nodes"]) if n["out"] == [i])
                ]["op"] in ("Transpose", "Reshape"):
                    i = self.emit("Contiguous", [i], self.shape(i))
                self.g["tensors"][i]["kind"] = "output"
                self.g["outputs"].append(i)
            return
        meta = node.meta.get("tensor_meta")
        if getattr(meta, "dtype", None) != torch.float32:
            raise ValueError(f"unsupported op or dtype {node.target}")
        shape = list(meta.shape)
        if node.op == "placeholder":
            i = self.tensor(node.name, shape, "input")
            self.g["inputs"].append(i)
            return i
        if node.op == "get_attr":
            return self.weight(
                node.target,
                (
                    gm.get_parameter(node.target)
                    if node.target in dict(gm.named_parameters())
                    else gm.get_buffer(node.target)
                ),
            )
        target = (
            gm.get_submodule(node.target) if node.op == "call_module" else node.target
        )
        if not node.args or node.args[0] not in ids:
            raise ValueError(f"unsupported op {target}")
        x = ids[node.args[0]]
        if target in ("reshape", "view", torch.reshape):
            return self.emit("Reshape", [x], shape, shape_attr=shape)
        if target in ("transpose", torch.transpose, "permute"):
            perm = list(range(len(shape)))
            if target == "permute":
                axes = node.args[1:]
                perm = [
                    i % len(shape)
                    for i in (axes[0] if isinstance(axes[0], (tuple, list)) else axes)
                ]
            else:
                i, j = node.args[1:]
                perm[i], perm[j] = perm[j], perm[i]
            out = self.emit("Transpose", [x], shape, perm=perm)
            self.strided.add(out)
            return out
        if target == "contiguous":
            return self.emit("Contiguous", [x], shape)
        if target in (operator.matmul, torch.matmul):
            rhs = node.args[1]
            tr = False
            if rhs.target == "transpose" and tuple(rhs.args[1:]) == (-2, -1):
                rhs = rhs.args[0]
                tr = True
            y = ids[rhs]
            if self.shape(x)[:-2] != self.shape(y)[:-2] or len(self.shape(x)) < 2:
                raise ValueError("unsupported MatMul batch")
            return self.emit(
                "MatMul", [x, y], shape, transA=False, transB=tr, alpha=1.0
            )
        if (
            target == operator.mul
            and len(node.args[0].users) == 1
            and isinstance(node.args[1], (int, float))
        ):
            prev = self.g["nodes"][-1]
            if prev["out"] == [x] and prev["op"] == "MatMul":
                prev["attrs"]["alpha"] *= float(node.args[1])
                return x
        if target == F.gelu or isinstance(target, nn.GELU):
            approx = getattr(
                target, "approximate", node.kwargs.get("approximate", "none")
            )
            return self.emit("Gelu", [x], shape, approx={"none": 0, "tanh": 1}[approx])
        if target in (F.softmax, torch.softmax) or isinstance(target, nn.Softmax):
            axis = getattr(
                target,
                "dim",
                node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else None),
            )
            if axis not in (-1, len(shape) - 1):
                raise ValueError("softmax requires last axis")
            return self.emit("Softmax", [x], shape, axis=-1)
        if isinstance(target, nn.LayerNorm):
            if (
                len(target.normalized_shape) != 1
                or target.weight is None
                or target.bias is None
            ):
                raise ValueError("unsupported LayerNorm")
            return self.emit(
                "LayerNorm",
                [
                    x,
                    self.weight(node.name + ".weight", target.weight),
                    self.weight(node.name + ".bias", target.bias),
                ],
                shape,
                axis=-1,
                eps=float(target.eps),
            )
        if isinstance(target, nn.Linear):
            flat = [self.shape(x)[0], target.in_features]
            if len(shape) != 2:
                import math

                flat[0] = math.prod(shape[:-1])
                x = self.emit("Reshape", [x], flat, shape_attr=flat)
            result = [flat[0], target.out_features]
            y = self.emit(
                "Gemm",
                [x, self.weight(node.name + ".weight", target.weight)],
                result,
                transB=True,
                alpha=1.0,
                beta=0.0,
            )
            if target.bias is not None:
                y = self.emit(
                    "Add", [y, self.weight(node.name + ".bias", target.bias)], result
                )
            return (
                y
                if len(shape) == 2
                else self.emit("Reshape", [y], shape, shape_attr=shape)
            )
        if target in (F.relu, torch.relu) or isinstance(target, nn.ReLU):
            return self.emit("Relu", [x], shape)
        if target in (operator.add, torch.add):
            if node.kwargs.get("alpha", 1) != 1 or node.args[1] not in ids:
                raise ValueError("unsupported add")
            y = ids[node.args[1]]
            if self.shape(x)[-len(self.shape(y)) :] != self.shape(y):
                raise ValueError("unsupported broadcast")
            return self.emit("Add", [x, y], shape)
        raise ValueError(f"unsupported op {target}")

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        blob = bytearray(
            struct.pack("<4sIIII", b"ASTW", 1, 0x01020304, 1, len(self.weights))
        )
        blob.extend(bytes(24 * len(self.weights)))
        for index, (i, data) in enumerate(self.weights.items()):
            blob.extend(bytes(-len(blob) % 64))
            self.g["tensors"][i]["w_off"] = len(blob)
            struct.pack_into(
                "<IQQI",
                blob,
                20 + 24 * index,
                i,
                len(blob),
                len(data),
                zlib.crc32(data),
            )
            blob.extend(data)
        (path / "weights.bin").write_bytes(blob)
        (path / "graph.json").write_text(json.dumps(self.g, indent=2))


@torch.no_grad()
def export(model, example, path):
    gm = torch.fx.symbolic_trace(model)
    ShapeProp(gm).propagate(*(example if isinstance(example, tuple) else (example,)))
    writer = Writer()
    ids = {}
    for node in gm.graph.nodes:
        ids[node] = writer.lower(node, gm, ids)
    writer.save(path)
    return writer.g
