"""CUDA graph capture of one simulated day (inference only).

The model code rebinds attributes to new tensors every step (``states.LAI = ...``), it does not
update tensors in place. To replay a captured step, the tensors a step *reads* must live at fixed
addresses, and the step's results must be written back into them:

1. A recorded eager step finds the "state paths": every attribute / dict entry / list slot,
   reachable from the engine, whose tensor is replaced during a step (states, rates, hidden
   states, kiosk entries, clocks, masks, AgroManager and engine flags, output stores ...).
2. Before capture, each state tensor is replaced by a private clone (aliasing between paths, e.g.
   a template attribute and its kiosk entry, is kept unless the paths diverge within a step).
3. The step is captured; at its end ``clone.copy_(result)`` is recorded for every state path, so
   after a replay the clones hold the new state (the inputs of the next replay). The Python
   attributes keep pointing at the captured result tensors, which every replay refreshes.

Tensors that are never replaced (parameters, tables, the in-place output/action buffers) are
read in place. Everything else about the SimulationObjects is unchanged.
"""
from __future__ import annotations

import torch

_SKIP_MODULES = ("pcse.input",)


def _walkable(v):
    if isinstance(v, (dict, list, tuple)):
        return True
    mod = type(v).__module__ or ""
    if not (mod.startswith("pcse") or mod.startswith("traitlets")):
        return False
    if mod.startswith(_SKIP_MODULES) or type(v).__name__ in ("WeatherDataContainer",):
        return False
    return hasattr(v, "__dict__")


def tensor_paths(root, skip=()):
    """{path: tensor} for all tensors reachable from ``root`` through pcse objects, dicts, lists
    and tuples. A path is a tuple of (kind, key) steps from the root ('d' dict item, 'l' list
    item, 't' tuple item, 'o' attribute), so it stays valid when containers are replaced."""
    out = {}
    seen = set(id(s) for s in skip)
    stack = [((), root)]
    while stack:
        path, obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        groups = []
        if isinstance(obj, dict):
            groups.append(("d", list(obj.items())))
        elif isinstance(obj, list):
            groups.append(("l", list(enumerate(obj))))
        elif isinstance(obj, tuple):
            groups.append(("t", list(enumerate(obj))))
        if hasattr(obj, "__dict__") and _walkable(obj) and not isinstance(obj, (list, tuple)):
            groups.append(("o", list(vars(obj).items())))
        children = []
        for kind, items in groups:
            for k, v in items:
                p = path + ((kind, k),)
                if isinstance(v, torch.Tensor):
                    out[p] = v
                elif _walkable(v):
                    children.append((p, v))
        stack.extend(reversed(children))
    return out


def _get(obj, step):
    kind, k = step
    if kind in ("d", "l", "t"):
        return dict.__getitem__(obj, k) if isinstance(obj, dict) else obj[k]
    return obj.__dict__[k]


def set_path(root, path, value):
    """Rebind the tensor at ``path``; tuples on the way are rebuilt (namedtuples keep their type)."""
    chain = [root]
    for step in path[:-1]:
        chain.append(_get(chain[-1], step))
    for depth in range(len(path) - 1, -1, -1):
        obj, (kind, k) = chain[depth], path[depth]
        if kind == "d":
            dict.__setitem__(obj, k, value)
            return
        if kind == "l":
            obj[k] = value
            return
        if kind == "o":
            obj.__dict__[k] = value
            return
        items = list(obj)          # tuple: rebuild and rebind it in its parent
        items[k] = value
        value = type(obj)._make(items) if hasattr(type(obj), "_make") else type(obj)(items)


class StepGraph:
    """Records the state paths of an engine step, captures the step and replays it."""

    def __init__(self, engine, step_fn, skip=()):
        self.engine = engine
        self.step_fn = step_fn
        self.skip = skip
        self.state = None        # set of path keys replaced every step
        self.split = set()       # paths that must not share an input buffer
        self.graph = None
        self.copies = 0

    def record(self):
        """Run one eager step and record which paths get new tensors."""
        before = tensor_paths(self.engine, self.skip)
        self.step_fn()
        after = tensor_paths(self.engine, self.skip)
        state = {p for p, t in after.items() if p in before and t is not before[p]}
        # paths that started as the same tensor but ended as different tensors (or that alias a
        # path which is not state) cannot share an input buffer
        groups = {}
        for p in state:
            groups.setdefault(id(before[p]), []).append(p)
        static_ids = {id(t) for p, t in before.items() if p not in state}
        split = set()
        for tid, ps in groups.items():
            if len({id(after[p]) for p in ps}) > 1 or tid in static_ids:
                split.update(ps)
        self.state, self.split = state, split

    def capture(self):
        """Capture one step (its Python runs once, its kernels run at the following replay)."""
        paths = tensor_paths(self.engine, self.skip)
        missing = [p for p in self.state if p not in paths]
        if missing:
            raise RuntimeError("CUDA graph: state paths disappeared: %s" % missing[:4])
        clones, start = {}, {}
        for p in sorted(self.state, key=len, reverse=True):
            t = paths[p]
            g = p if p in self.split else id(t)
            c = clones.get(g)
            if c is None:
                c = clones[g] = t.detach().clone()
            start[p] = c
        for p, c in start.items():
            set_path(self.engine, p, c)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            self.step_fn()
            after = tensor_paths(self.engine, self.skip)
            extra = [p for p, t in after.items() if p in paths and p not in self.state and t is not paths[p]]
            if extra:
                raise RuntimeError("CUDA graph: tensors replaced outside the recorded state: %s" % extra[:4])
            done = {}
            for p in self.state:
                b, a = after[p], start[p]
                if b is a:
                    continue
                prev = done.get(id(a))
                if prev is not None:
                    if prev is not b:
                        raise RuntimeError("CUDA graph: aliased state diverged at %s" % (p,))
                    continue
                a.copy_(b.detach())
                done[id(a)] = b
        self.copies = len(done)
        self.graph = graph
        # the graph reads these tensors by address: keep them alive (input clones, and every tensor
        # reachable at capture time, e.g. parameters held only by replaced objects)
        self._keepalive = (start, paths)
        return graph

    def replay(self):
        self.graph.replay()
