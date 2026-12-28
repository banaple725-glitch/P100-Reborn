"""Architecture-neutral GGUF mapping for applications using the expert executor.
Pass a model description with tensor *names*. Offsets and dtypes are always
taken from the file, including after an adapter or checkpoint is merged.
This interface does not imply native support for every attention architecture.
"""
from pathlib import Path
import json
from p60_model import GGUF, Model, Layer, Route

def semantic_map(spec, header:GGUF):
    spec=dict(spec)
    spec.pop("tensors",None)
    spec.pop("extensions",None)
    fmt=spec.pop("format","p60-model-v1")
    order=spec.pop("gate_up_order",None)
    if fmt!="p60-model-v1":raise ValueError("unknown description version")
    arch=spec["architecture"]
    if not isinstance(arch,str) or not arch or arch!=header.meta.get("general.architecture"):
        raise ValueError("source architecture mismatch")
    for key in ("hidden","max_context","context"):
        if type(spec[key]) is not int or spec[key]<=0:raise ValueError(key)
    if type(spec["layers"]) is not list or not spec["layers"]:raise ValueError("missing layers")
    md={k[len(arch)+1:]:v for k,v in header.meta.items() if k.startswith(arch+".")}
    if md.get("nextn_predict_layers",0) or any(n.startswith("mtp.") for n in header.tensors):
        raise ValueError("unsupported prediction layers")
    definition=spec.pop("route",None)
    route=Route(**definition) if definition is not None else None
    if route:
        route.validate()
        for v in (route.experts,route.top_k,route.groups,route.kept_groups):
            if type(v) is not int:raise ValueError("non-integer routing size")
        if type(route.selection_bias) is not bool:raise ValueError("selection bias")
    for key,expected in [("embedding_length",spec["hidden"]),("block_count",len(spec["layers"])),
                         ("expert_count",route.experts if route else 0),
                         ("expert_used_count",route.top_k if route else 0)]:
        if key in md and md[key]!=expected:raise ValueError(key+" disagrees with GGUF")
    if "context_length" in md and spec["max_context"]>md["context_length"]:
        raise ValueError("context exceeds GGUF")
    for key in ("norm","precision","rope"):
        if not isinstance(spec[key],dict):raise ValueError(key+" object required")
    if not spec["precision"]:raise ValueError("explicit precision contract required")
    layers=[]
    for i,rec in enumerate(spec.pop("layers")):
        l=Layer(**rec)
        if any(type(x) is not int or x<0 for x in (l.index,l.dim,l.value_dim,l.heads,l.kv_heads,l.intermediate,l.shared,l.shared_count,l.dense_intermediate)):
            raise ValueError("integer shapes required")
        if not isinstance(l.state,dict) or not isinstance(l.weights,dict):raise ValueError("invalid layer data")
        if not isinstance(l.state.get("bytes"),int) or l.state["bytes"]<0:raise ValueError("missing KV or recurrent size")
        if l.attention in ("MHA","GQA","MQA"):
            actual="MHA" if l.kv_heads==l.heads else "MQA" if l.kv_heads==1 else "GQA"
            if actual!=l.attention:raise ValueError("attention ratio")
        if l.routed and route is None:raise ValueError("missing routed FFN policy")
        required={"router","down"} if l.routed else {"down"}
        if "gate_up" in l.weights:
            if order!="gate_then_up" or "gate" in l.weights or "up" in l.weights:raise ValueError("ambiguous paired matrix")
            required.add("gate_up")
        elif l.feed=='linear':required.add("up")
        else:required.update(("gate","up"))
        if l.shared:required.update(("shared_down","shared_up","shared_act"))
        if l.shared_gate=="sigmoid":required.add("shared_gate")
        if l.routed and route.selection_bias:required.add("selection_bias")
        if required!=set(l.weights):
            raise ValueError(f"layer {i} unsupported or missing FFN roles {required.symmetric_difference(l.weights)}")
        for name in l.weights.values():
            if name not in header.tensors:raise ValueError(f"no GGUF tensor {name}")
        if len(set(l.weights.values()))!=len(l.weights):raise ValueError("overlapping logical roles")
        if not l.routed:
            if l.feed=='linear' and 'gate_up' in l.weights:raise ValueError('paired projection on ungated FFN')
            h,w=spec['hidden'],l.width
            shapes={'up':[h,w],'gate':[h,w],'gate_up':[h,2*w],'down':[w,h]}
            for role,name in l.weights.items():
                if header.tensors[name]['ne']!=shapes[role]:
                    raise ValueError(f"incorrect dense {role} shape in layer {i}")
        layers.append(l)
    ext={"data_start":header.start,"weights_bytes":sum(v["bytes"] for v in header.tensors.values()),"metadata":md}
    if order is not None:ext["gate_up_order"]=order
    out=Model(**spec,route=route,layers=layers,tensors=header.tensors,extensions=ext)
    out.validate()
    return out
def load_mapping(gguf:Path,description:Path):
    return semantic_map(json.loads(description.read_text(encoding="utf8")),GGUF(gguf))
def portable_mapping(m:Model):
    info=m.encode()
    info.pop("tensors")
    ext=info.pop("extensions")
    if "gate_up_order" in ext:info["gate_up_order"]=ext["gate_up_order"]
    return {"format":"p60-model-v1",**info}

