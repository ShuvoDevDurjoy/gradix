from gradix.tensor import Tensor


class Module:
    def __init__(self, name=None, **kwargs):
        self.name = name
        self.config = dict(kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def zero_grad(self):
        for p in self.parameters():
            p.grad = p.xp.zeros_like(p.data)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def parameters(self):
        params = []
        seen = set()

        def _collect(obj):
            if isinstance(obj, Tensor):
                if obj.requires_grad and id(obj) not in seen:
                    seen.add(id(obj))
                    params.append(obj)
            elif isinstance(obj, Module):
                for p in obj.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _collect(item)
            elif isinstance(obj, dict):
                for item in obj.values():
                    _collect(item)

        for value in self.__dict__.values():
            _collect(value)
        return params