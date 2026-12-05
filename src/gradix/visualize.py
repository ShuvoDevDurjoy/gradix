from graphviz import Digraph

from gradix.tensor import Tensor
from gradix.nn.modules import Module


_GRAPH_ATTR = {
    "rankdir": "LR",
    "bgcolor": "#FFFFFF",
    "pad": "0.25",
    "nodesep": "0.35",
    "ranksep": "0.55",
    "splines": "spline",
    "fontname": "Helvetica",
    "label": "Gradix computation graph",
    "labelloc": "t",
    "fontsize": "18",
    "fontcolor": "#243247",
}

_NODE_ATTR = {"fontname": "Helvetica", "fontsize": "10", "margin": "0.12,0.08"}
_EDGE_ATTR = {"fontname": "Helvetica", "fontsize": "9", "color": "#718096", "arrowsize": "0.7"}


def visualize_computation_graph(
    output_tensor,
    filename="computation_graph",
    format="png",
    view=True,
    c_view_options=(),
):
    if not isinstance(output_tensor, Tensor):
        raise TypeError("output_tensor must be a Tensor")

    options = set(c_view_options)
    dot = Digraph("gradix_computation", format=format, graph_attr=_GRAPH_ATTR)
    dot.attr("node", **_NODE_ATTR)
    dot.attr("edge", **_EDGE_ATTR)
    visited = set()

    def add_tensor(tensor):
        tensor_id = str(id(tensor))
        if tensor_id in visited:
            return
        visited.add(tensor_id)

        label = tensor.name or "Tensor"
        label += f"\nshape: {tensor.shape}  dtype: {tensor.data.dtype}"
        if tensor.requires_grad:
            label += "\nrequires_grad"
        if "data" in options and tensor.ndim == 0:
            label += f"\ndata: {tensor.data}"
        if "grad" in options and tensor.ndim == 0:
            label += f"\ngrad: {tensor.grad}"

        is_output = tensor is output_tensor
        dot.node(
            tensor_id,
            label=label,
            shape="box",
            style="rounded,filled",
            color="#3973AC" if is_output else "#6B8198",
            fillcolor="#DCEBFA" if is_output else "#F4F7FA",
            penwidth="2" if is_output else "1",
        )

        if tensor._op:
            op_id = f"{tensor_id}_op"
            dot.node(
                op_id,
                label=tensor._op,
                shape="ellipse",
                style="filled",
                color="#C47B19",
                fillcolor="#FFF0D6",
            )
            dot.edge(op_id, tensor_id, color="#3973AC", penwidth="1.4")

        for parent in tensor._prevs:
            add_tensor(parent)
            if tensor._op:
                dot.edge(str(id(parent)), f"{tensor_id}_op")
            else:
                dot.edge(str(id(parent)), tensor_id)

    add_tensor(output_tensor)
    if not view:
        dot.render(filename, view=False, cleanup=True)
    return dot


def visualize_module(
    module,
    max_depth=None,
    filename="module_graph",
    format="png",
    view=True,
    c_view_options=(),
):
    if not isinstance(module, Module):
        raise TypeError("module must be a Module")

    options = set(c_view_options)
    graph_attr = {
        **_GRAPH_ATTR,
        'label' : "Gradix module Graph"
    }
    dot = Digraph("gradix_module", format=format, graph_attr=graph_attr)
    dot.attr("node", **_NODE_ATTR)
    dot.attr("edge", **_EDGE_ATTR)
    visited = set()

    def iter_objects(value, path):
        if isinstance(value, (Module, Tensor)):
            yield path, value
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                yield from iter_objects(item, f"{path}[{index}]")
        elif isinstance(value, dict):
            for key, item in value.items():
                yield from iter_objects(item, f"{path}[{key}]")

    def add_tensor(tensor, role_name):
        tensor_id = str(id(tensor))
        if tensor_id in visited:
            return tensor_id
        visited.add(tensor_id)

        label = tensor.name or role_name
        label += f"\nshape: {tensor.shape}  dtype: {tensor.data.dtype}"
        if tensor.requires_grad:
            label += "\ntrainable"
        if "data" in options and tensor.ndim == 0:
            label += f"\ndata: {tensor.data}"
        if "grad" in options and tensor.ndim == 0:
            label += f"\ngrad: {tensor.grad}"
        dot.node(tensor_id, label=label, shape="box", style="rounded,filled", color="#64836D", fillcolor="#E8F3E9")
        return tensor_id

    def add_module(current, depth=0, role_name=None):
        module_id = str(id(current))
        if module_id in visited:
            return module_id
        visited.add(module_id)

        class_name = type(current).__name__
        title = getattr(current, "name", None) or role_name or class_name
        label = f"{title}\n{class_name}"
        if "params" in options:
            label += f"\nparameters: {sum(p.data.size for p in current.parameters())}"
        config = getattr(current, "config", {})
        if "config" in options and config:
            label += "\n" + "\n".join(f"{key}: {value}" for key, value in config.items())

        at_limit = max_depth is not None and depth >= max_depth
        if at_limit:
            label += "\n…"
        dot.node(
            module_id,
            label=label,
            shape="component",
            style="filled",
            color="#3973AC",
            fillcolor="#DCEBFA",
            penwidth="1.4",
        )
        if at_limit:
            return module_id

        for attr, value in current.__dict__.items():
            if attr.startswith("_") or attr == "config":
                continue
            for path, child in iter_objects(value, attr):
                if isinstance(child, Module):
                    child_id = add_module(child, depth + 1, path)
                    dot.edge(module_id, child_id, label=path, color="#3973AC")
                elif "tensors" in options:
                    tensor_id = add_tensor(child, path)
                    dot.edge(module_id, tensor_id, label=path, style="dashed", color="#64836D")
        return module_id

    add_module(module)
    if not view:
        dot.render(filename, view=False, cleanup=True)
    return dot
