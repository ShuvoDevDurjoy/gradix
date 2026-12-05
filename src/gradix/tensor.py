import numpy as np

from .config import cp, GPU_AVAILABLE, DEVICE

def get_array_module(device="cpu"):
    if device == "cuda":
        if not GPU_AVAILABLE:
            raise RuntimeError("CuPy is not installed. Install cupy to use CUDA.")
        return cp
    if device != "cpu":
        raise ValueError(f"Unsupported device: {device}")
    return np


def to_numpy(array):
    if GPU_AVAILABLE and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)


class Tensor:
    __array_priority__ = 1000

    def __init__(
        self,
        data,
        requires_grad=False,
        dtype=None,
        device=None,
        name=None
    ):
        if device is None:
            device = DEVICE

        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")

        self.device = device
        self.xp = get_array_module(device)
        self.name = name
        self.requires_grad = bool(requires_grad)

        if isinstance(data, Tensor):
            data = data.data

        if dtype is None:
            self.data = self.xp.asarray(data)
        else:
            self.data = self.xp.asarray(data, dtype=dtype)

        self.grad = None
        self._prevs = ()
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def size(self):
        return self.data.size

    @property
    def T(self):
        return self.transpose()

    def __repr__(self):
        return (
            f"Tensor(data={to_numpy(self.data)!r}, "
            f"grad={to_numpy(self.grad) if self.grad is not None else None}, "
            f"requires_grad={self.requires_grad}, "
            f"device='{self.device}')"
        )

    def __len__(self):
        return len(self.data)

    def __array__(self, dtype=None):
        result = to_numpy(self.data)
        if dtype is not None:
            result = result.astype(dtype)
        return result

    def numpy(self):
        return to_numpy(self.data)

    def tolist(self):
        return self.numpy().tolist()

    def item(self):
        return self.data.item()
    
    # This funciton detach a tensor from computation graph
    def detach(self):
        return Tensor(self.data.copy(), requires_grad=False, device=self.device)

    # This function creates a copy and return it
    # if current copy requires grad then the grad shall be followed backward to the parent
    # so in such case we have to implement the backward function or leave it
    def clone(self):
        out = Tensor(self.data.copy(),requires_grad=self.requires_grad,device=self.device)

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(out.grad)

            out._backward = _backward

        return out

    # convert a tensor to specific device tensor
    def to(self, device):
        return Tensor(
            to_numpy(self.data) if device == "cpu" else self.data,
            requires_grad=self.requires_grad,
            dtype=self.dtype,
            device=device
        )

    #convert a tensor to desired type
    # converting a floating point tensor into int, may loose information
    def astype(self, dtype):
        out = Tensor(
            self.data.astype(dtype),
            requires_grad=self.requires_grad,
            device=self.device
        )
        # if current tensor requires grad only then the returning tensor will participate in computation graph
        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(out.grad.astype(self.dtype))

            out._backward = _backward

        return out

    #convert a given value(tensor or array) into tensor matching the device to calling tensor device
    def _convert(self, value):
        if isinstance(value, Tensor):
            if value.device != self.device:
                return Tensor(
                    value.data,
                    requires_grad=value.requires_grad,
                    device=self.device
                )
            return value

        return Tensor(
            value,
            dtype=self.dtype,
            device=self.device
        )


    def _unbroadcast(self, grad, target_shape):
        # case when grad has shape [1, 2, 3, 4, 5] but target shape is [1, 4, 1]
        # following loop eliminate the dimension from the begining
        while grad.ndim > len(target_shape):
            grad = grad.sum(axis=0)
        # after doing the previous operation we have grad.shape = [3, 4, 5]
        # and target shape = [1, 4, 1]
        # so we sum accross the non 1 dimension and keep the dimension
        for axis, size in enumerate(target_shape):
            if size == 1 and grad.shape[axis] != 1:
                grad = grad.sum(axis=axis, keepdims=True)
        # This is not necessary but it does one important thing
        # what if the shape after reduction does not match yet
        # for example: if the target shape were [1, 5, 1] in this case this will through an error
        return grad.reshape(target_shape)

    def _accumulate_grad(self, grad):
        if not self.requires_grad:
            return

        grad = self.xp.asarray(grad, dtype=self.dtype)

        if self.grad is None:
            self.grad = grad.copy()
        else:
            self.grad += grad

    def _build_topo(self):
        topo = []
        visited = set()

        def visit(node):
            if id(node) in visited:
                return

            visited.add(id(node))

            for parent in node._prevs:
                visit(parent)

            topo.append(node)

        visit(self)
        return topo

    def backward(self, grad=None):
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward() on a tensor without gradients.")

        if grad is None:
            if self.size != 1:
                raise RuntimeError("Gradient must be provided for non-scalar tensors.")
            grad = self.xp.ones_like(self.data)
        else:
            if isinstance(grad, Tensor):
                grad = grad.data

            grad = self.xp.asarray(grad, dtype=self.dtype)

            if grad.shape != self.shape:
                raise ValueError(
                    f"Gradient shape {grad.shape} does not match "
                    f"tensor shape {self.shape}."
                )

        # build the topological sorting of the computation graph
        topo = self._build_topo()
        # and set all grad to be None initially
        for node in topo:
            if node._prevs:
                node.grad = None
        # set the gradient of the current tensor
        # if grad is given and shape matches the tensor data shape then grad is used
        # else grad is set to ones_like in accumulate grad
        self._accumulate_grad(grad)
        # now apply the backward pass from parent to childrens
        for node in reversed(topo):
            node._backward()

    # set all grads to zero or None
    def zero_grad(self, set_to_none=True):
        if set_to_none:
            self.grad = None
        else:
            self.grad = self.xp.zeros_like(self.data)

    # This is a helper method whose job is to normalize axes
    @staticmethod
    def _normalize_axis(axis, ndim):
        # for example: sum(axis = None) this will handle this case and will return axis,
        # so that the operation is applied in all dimension
        if axis is None:
            return tuple(range(ndim))
        # in case axis is integer, it will convert this into tuple
        if isinstance(axis, int):
            axis = (axis,)

        # ***** but an integer or tuple of integers can be a negative number and even a value larger than ndim******
        # converts all negative axes into positive axes
        normalized = tuple(
            a + ndim if a < 0 else a
            for a in axis
        )
        # check if the axis contain duplicates, since we can not apply operation on duplicate axes
        if len(set(normalized)) != len(normalized):
            raise ValueError("Duplicate axes are not allowed.")
        #checks if any axis value is smaller than 0 or larger than or equal to number of dimension
        if any(a < 0 or a >= ndim for a in normalized):
            raise ValueError("Axis out of range.")

        return normalized

    # This 
    @staticmethod
    def _expand_reduced(grad, axes, ndim, keepdims):
        if keepdims:
            return grad

        for axis in sorted(axes):
            grad = np.expand_dims(grad, axis=axis)

        return grad

    @staticmethod
    def zeros(shape, dtype=np.float32, device=None, requires_grad=False):
        device = DEVICE if device is None else device
        xp = get_array_module(device)
        return Tensor(
            xp.zeros(shape, dtype=dtype),
            requires_grad=requires_grad,
            device=device
        )

    @staticmethod
    def ones(shape, dtype=np.float32, device=None, requires_grad=False):
        device = DEVICE if device is None else device
        xp = get_array_module(device)
        return Tensor(
            xp.ones(shape, dtype=dtype),
            requires_grad=requires_grad,
            device=device
        )

    @staticmethod
    def full(shape, fill_value, dtype=np.float32, device=None, requires_grad=False):
        device = DEVICE if device is None else device
        xp = get_array_module(device)
        return Tensor(
            xp.full(shape, fill_value, dtype=dtype),
            requires_grad=requires_grad,
            device=device
        )

    @staticmethod
    def randn(shape, dtype=np.float32, device=None, requires_grad=False):
        device = DEVICE if device is None else device
        xp = get_array_module(device)
        data = xp.random.randn(*shape).astype(dtype)
        return Tensor(data, requires_grad=requires_grad, device=device)

    @staticmethod
    def rand(shape, dtype=np.float32, device=None, requires_grad=False):
        device = DEVICE if device is None else device
        xp = get_array_module(device)
        data = xp.random.rand(*shape).astype(dtype)
        return Tensor(data, requires_grad=requires_grad, device=device)

    @staticmethod
    def arange(*args, dtype=None, device=None, requires_grad=False):
        device = DEVICE if device is None else device
        xp = get_array_module(device)
        return Tensor(
            xp.arange(*args, dtype=dtype),
            requires_grad=requires_grad,
            device=device
        )

    @staticmethod
    def eye(n, m=None, dtype=np.float32, device=None, requires_grad=False):
        device = DEVICE if device is None else device
        xp = get_array_module(device)
        return Tensor(
            xp.eye(n, M=m, dtype=dtype),
            requires_grad=requires_grad,
            device=device
        )

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])

        out = Tensor(
            self.data.reshape(*shape),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(out.grad.reshape(self.shape))

            out._backward = _backward

        return out

    def view(self, *shape):
        return self.reshape(*shape)

    def flatten(self, start_dim=0, end_dim=-1):
        start_dim = start_dim + self.ndim if start_dim < 0 else start_dim
        end_dim = end_dim + self.ndim if end_dim < 0 else end_dim

        if start_dim < 0 or end_dim >= self.ndim or start_dim > end_dim:
            raise ValueError("Invalid flatten dimensions.")

        new_shape = (
            self.shape[:start_dim]
            + (int(np.prod(self.shape[start_dim:end_dim + 1])),)
            + self.shape[end_dim + 1:]
        )

        return self.reshape(new_shape)

    def transpose(self, *axes):
        if not axes:
            axes = tuple(reversed(range(self.ndim)))
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])

        out = Tensor(
            self.xp.transpose(self.data, axes),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            inverse = tuple(np.argsort(axes))
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(
                        self.xp.transpose(out.grad, inverse)
                    )

            out._backward = _backward

        return out

    def permute(self, *axes):
        return self.transpose(*axes)

    def swapaxes(self, axis1, axis2):
        axes = list(range(self.ndim))
        axes[axis1], axes[axis2] = axes[axis2], axes[axis1]
        return self.transpose(axes)

    def unsqueeze(self, axis):
        axis = axis + self.ndim + 1 if axis < 0 else axis

        if axis < 0 or axis > self.ndim:
            raise ValueError("Axis out of range.")

        return self.reshape(
            self.shape[:axis] + (1,) + self.shape[axis:]
        )

    def squeeze(self, axis=None):
        out = Tensor(
            self.xp.squeeze(self.data, axis=axis),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(out.grad.reshape(self.shape))

            out._backward = _backward

        return out

    def broadcast_to(self, shape):
        out = Tensor(
            self.xp.broadcast_to(self.data, shape),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(
                        self._unbroadcast(out.grad, self.shape)
                    )

            out._backward = _backward

        return out

    @staticmethod
    def cat(tensors, axis=0):
        tensors = list(tensors)

        if not tensors:
            raise ValueError("cat() requires at least one tensor.")

        device = tensors[0].device
        xp = get_array_module(device)
        tensors = [
            t if isinstance(t, Tensor) else Tensor(t, device=device)
            for t in tensors
        ]

        if any(t.device != device for t in tensors):
            raise ValueError("All tensors must be on the same device.")

        out = Tensor(
            xp.concatenate([t.data for t in tensors], axis=axis),
            requires_grad=any(t.requires_grad for t in tensors),
            device=device
        )

        sizes = [t.shape[axis] for t in tensors]
        boundaries = np.cumsum(sizes)[:-1]
        slices = []
        start = 0

        for size in sizes:
            end = start + size
            slices.append((start, end))
            start = end

        out._prevs = tuple(t for t in tensors if t.requires_grad)

        def _backward():
            if out.grad is None:
                return

            for tensor, (start, end) in zip(tensors, slices):
                if not tensor.requires_grad:
                    continue

                index = [slice(None)] * out.ndim
                index[axis] = slice(start, end)
                tensor._accumulate_grad(out.grad[tuple(index)])

        out._backward = _backward
        return out

    @staticmethod
    def concat(tensors, axis=0):
        return Tensor.cat(tensors, axis=axis)

    @staticmethod
    def stack(tensors, axis=0):
        tensors = list(tensors)

        if not tensors:
            raise ValueError("stack() requires at least one tensor.")

        device = tensors[0].device
        xp = get_array_module(device)
        tensors = [
            t if isinstance(t, Tensor) else Tensor(t, device=device)
            for t in tensors
        ]

        if any(t.device != device for t in tensors):
            raise ValueError("All tensors must be on the same device.")

        out = Tensor(
            xp.stack([t.data for t in tensors], axis=axis),
            requires_grad=any(t.requires_grad for t in tensors),
            device=device
        )

        out._prevs = tuple(t for t in tensors if t.requires_grad)

        def _backward():
            if out.grad is None:
                return

            for i, tensor in enumerate(tensors):
                if tensor.requires_grad:
                    tensor._accumulate_grad(
                        xp.take(out.grad, i, axis=axis)
                    )

        out._backward = _backward
        return out

    def gather(self, axis, index):
        index = self.xp.asarray(index, dtype=self.xp.int64)

        if index.ndim != self.ndim:
            raise ValueError("index must have the same number of dimensions.")

        axis = axis + self.ndim if axis < 0 else axis

        if axis < 0 or axis >= self.ndim:
            raise ValueError("Axis out of range.")

        for dim in range(self.ndim):
            if dim != axis and index.shape[dim] > self.shape[dim]:
                raise ValueError("Invalid gather index shape.")

        out = Tensor(
            self.xp.take_along_axis(self.data, index, axis=axis),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is None:
                    return

                coords = list(self.xp.indices(index.shape))
                coords[axis] = index
                self.xp.add.at(
                    self.grad_buffer(),
                    tuple(coords),
                    out.grad
                )

            out._backward = _backward

        return out

    def grad_buffer(self):
        if self.grad is None:
            self.grad = self.xp.zeros_like(self.data)
        return self.grad

    def __getitem__(self, index):
        out = Tensor(
            self.data[index],
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is None:
                    return

                grad = self.xp.zeros_like(self.data)
                self.xp.add.at(grad, index, out.grad)
                self._accumulate_grad(grad)

            out._backward = _backward

        return out

    def __add__(self, other):
        other = self._convert(other)

        out = Tensor(
            self.data + other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            device=self.device
        )

        out._prevs = tuple(
            t for t in (self, other) if t.requires_grad
        )

        def _backward():
            if out.grad is None:
                return

            if self.requires_grad:
                self._accumulate_grad(
                    self._unbroadcast(out.grad, self.shape)
                )

            if other.requires_grad:
                other._accumulate_grad(
                    other._unbroadcast(out.grad, other.shape)
                )

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-self._convert(other))

    def __rsub__(self, other):
        return self._convert(other) - self

    def __mul__(self, other):
        other = self._convert(other)

        out = Tensor(
            self.data * other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            device=self.device
        )

        out._prevs = tuple(
            t for t in (self, other) if t.requires_grad
        )

        def _backward():
            if out.grad is None:
                return

            if self.requires_grad:
                self._accumulate_grad(
                    self._unbroadcast(
                        out.grad * other.data,
                        self.shape
                    )
                )

            if other.requires_grad:
                other._accumulate_grad(
                    other._unbroadcast(
                        out.grad * self.data,
                        other.shape
                    )
                )

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = self._convert(other)

        out = Tensor(
            self.data / other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            device=self.device
        )

        out._prevs = tuple(
            t for t in (self, other) if t.requires_grad
        )

        def _backward():
            if out.grad is None:
                return

            if self.requires_grad:
                self._accumulate_grad(
                    self._unbroadcast(
                        out.grad / other.data,
                        self.shape
                    )
                )

            if other.requires_grad:
                other._accumulate_grad(
                    other._unbroadcast(
                        -out.grad * self.data / (other.data ** 2),
                        other.shape
                    )
                )

        out._backward = _backward
        return out

    def __rtruediv__(self, other):
        return self._convert(other) / self

    def __pow__(self, power):
        power = self._convert(power)

        out = Tensor(
            self.data ** power.data,
            requires_grad=self.requires_grad or power.requires_grad,
            device=self.device
        )

        out._prevs = tuple(
            t for t in (self, power) if t.requires_grad
        )

        def _backward():
            if out.grad is None:
                return

            if self.requires_grad:
                grad = (
                    out.grad
                    * power.data
                    * (self.data ** (power.data - 1))
                )
                self._accumulate_grad(
                    self._unbroadcast(grad, self.shape)
                )

            if power.requires_grad:
                grad = out.grad * out.data * self.xp.log(self.data)
                power._accumulate_grad(
                    power._unbroadcast(grad, power.shape)
                )

        out._backward = _backward
        return out

    def __rpow__(self, base):
        return self._convert(base) ** self

    def __neg__(self):
        out = Tensor(
            -self.data,
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(-out.grad)

            out._backward = _backward

        return out

    def __matmul__(self, other):
        other = self._convert(other)

        if self.ndim == 0 or other.ndim == 0:
            raise ValueError("matmul() does not accept scalar tensors.")

        out = Tensor(
            self.data @ other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            device=self.device
        )

        out._prevs = tuple(
            t for t in (self, other) if t.requires_grad
        )

        def _backward():
            if out.grad is None:
                return

            a = self.data
            b = other.data
            g = out.grad

            a_vector = a.ndim == 1
            b_vector = b.ndim == 1

            a2 = self.xp.expand_dims(a, -2) if a_vector else a
            b2 = self.xp.expand_dims(b, -1) if b_vector else b

            if a_vector and b_vector:
                g2 = g.reshape((1, 1))
            elif a_vector:
                g2 = self.xp.expand_dims(g, -2)
            elif b_vector:
                g2 = self.xp.expand_dims(g, -1)
            else:
                g2 = g

            if self.requires_grad:
                ga = g2 @ self.xp.swapaxes(b2, -1, -2)

                if a_vector:
                    ga = self.xp.squeeze(ga, axis=-2)

                self._accumulate_grad(
                    self._unbroadcast(ga, self.shape)
                )

            if other.requires_grad:
                gb = self.xp.swapaxes(a2, -1, -2) @ g2

                if b_vector:
                    gb = self.xp.squeeze(gb, axis=-1)

                other._accumulate_grad(
                    other._unbroadcast(gb, other.shape)
                )

        out._backward = _backward
        return out

    def exp(self):
        out = Tensor(
            self.xp.exp(self.data),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(out.grad * out.data)

            out._backward = _backward

        return out

    def log(self):
        out = Tensor(
            self.xp.log(self.data),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(out.grad / self.data)

            out._backward = _backward

        return out

    def sqrt(self):
        out = Tensor(
            self.xp.sqrt(self.data),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(
                        out.grad / (2 * out.data)
                    )

            out._backward = _backward

        return out

    def abs(self):
        out = Tensor(
            self.xp.abs(self.data),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(
                        out.grad * self.xp.sign(self.data)
                    )

            out._backward = _backward

        return out

    def tanh(self):
        out = Tensor(
            self.xp.tanh(self.data),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(
                        out.grad * (1 - out.data ** 2)
                    )

            out._backward = _backward

        return out

    def sigmoid(self):
        positive = self.data >= 0
        result = self.xp.empty_like(self.data, dtype=self.xp.result_type(self.data, self.xp.float32))

        result[positive] = 1 / (1 + self.xp.exp(-self.data[positive]))

        exp_x = self.xp.exp(self.data[~positive])
        result[~positive] = exp_x / (1 + exp_x)

        out = Tensor(
            result,
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(
                        out.grad * out.data * (1 - out.data)
                    )

            out._backward = _backward

        return out

    def relu(self):
        out = Tensor(
            self.xp.maximum(self.data, 0),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    self._accumulate_grad(
                        out.grad * (self.data > 0)
                    )

            out._backward = _backward

        return out

    def leaky_relu(self, negative_slope=0.01):
        out = Tensor(
            self.xp.where(
                self.data > 0,
                self.data,
                negative_slope * self.data
            ),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    derivative = self.xp.where(
                        self.data > 0,
                        1.0,
                        negative_slope
                    )
                    self._accumulate_grad(out.grad * derivative)

            out._backward = _backward

        return out

    def elu(self, alpha=1.0):
        out = Tensor(
            self.xp.where(
                self.data > 0,
                self.data,
                alpha * self.xp.expm1(self.data)
            ),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    derivative = self.xp.where(
                        self.data > 0,
                        1.0,
                        alpha * self.xp.exp(self.data)
                    )
                    self._accumulate_grad(out.grad * derivative)

            out._backward = _backward

        return out

    def softplus(self):
        return self.maximum(0) + (1.0 + (-self.abs()).exp()).log()

    def swish(self):
        return self * self.sigmoid()

    def gelu(self):
        coefficient = np.sqrt(2.0 / np.pi)
        return 0.5 * self * (
            1.0 + (coefficient * (self + 0.044715 * (self ** 3))).tanh()
        )

    def clip(self, min_value=None, max_value=None):
        low = -np.inf if min_value is None else min_value
        high = np.inf if max_value is None else max_value

        out = Tensor(
            self.xp.clip(self.data, low, high),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    mask = (self.data >= low) & (self.data <= high)
                    self._accumulate_grad(out.grad * mask)

            out._backward = _backward

        return out

    def sum(self, axis=None, keepdims=False):
        axes = self._normalize_axis(axis, self.ndim)

        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is not None:
                    grad = out.grad

                    if not keepdims:
                        for a in sorted(axes):
                            grad = self.xp.expand_dims(grad, axis=a)

                    self._accumulate_grad(
                        self.xp.broadcast_to(grad, self.shape)
                    )

            out._backward = _backward

        return out

    def mean(self, axis=None, keepdims=False):
        axes = self._normalize_axis(axis, self.ndim)
        count = int(np.prod([self.shape[a] for a in axes]))

        return self.sum(axis=axis, keepdims=keepdims) / count

    def max(self, axis=None, keepdims=False):
        axes = self._normalize_axis(axis, self.ndim)
        max_keep = self.data.max(axis=axis, keepdims=True)

        out_data = (
            max_keep
            if keepdims
            else self.xp.squeeze(max_keep, axis=axes)
        )

        out = Tensor(
            out_data,
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is None:
                    return

                grad = out.grad

                if not keepdims:
                    for a in sorted(axes):
                        grad = self.xp.expand_dims(grad, axis=a)

                mask = self.data == max_keep
                count = mask.sum(axis=axis, keepdims=True)

                self._accumulate_grad(
                    mask * self.xp.broadcast_to(grad, self.shape)
                    / count
                )

            out._backward = _backward

        return out

    def min(self, axis=None, keepdims=False):
        axes = self._normalize_axis(axis, self.ndim)
        min_keep = self.data.min(axis=axis, keepdims=True)

        out_data = (
            min_keep
            if keepdims
            else self.xp.squeeze(min_keep, axis=axes)
        )

        out = Tensor(
            out_data,
            requires_grad=self.requires_grad,
            device=self.device
        )

        if self.requires_grad:
            out._prevs = (self,)

            def _backward():
                if out.grad is None:
                    return

                grad = out.grad

                if not keepdims:
                    for a in sorted(axes):
                        grad = self.xp.expand_dims(grad, axis=a)

                mask = self.data == min_keep
                count = mask.sum(axis=axis, keepdims=True)

                self._accumulate_grad(
                    mask * self.xp.broadcast_to(grad, self.shape)
                    / count
                )

            out._backward = _backward

        return out

    def var(self, axis=None, keepdims=False, ddof=0):
        axes = self._normalize_axis(axis, self.ndim)
        count = int(np.prod([self.shape[a] for a in axes]))

        if count <= ddof:
            raise ValueError("ddof must be smaller than the number of elements.")

        mean_keep = self.mean(axis=axis, keepdims=True)
        variance = ((self - mean_keep) ** 2).sum(
            axis=axis,
            keepdims=keepdims
        ) / (count - ddof)

        return variance

    def std(self, axis=None, keepdims=False, ddof=0):
        return self.var(axis=axis, keepdims=keepdims, ddof=ddof).sqrt()

    def maximum(self, other):
        other = self._convert(other)

        out = Tensor(
            self.xp.maximum(self.data, other.data),
            requires_grad=self.requires_grad or other.requires_grad,
            device=self.device
        )

        out._prevs = tuple(
            t for t in (self, other) if t.requires_grad
        )

        def _backward():
            if out.grad is None:
                return

            left_mask = self.data > other.data
            right_mask = self.data < other.data
            tie_mask = self.data == other.data

            if self.requires_grad:
                grad = out.grad * (
                    left_mask.astype(self.dtype)
                    + 0.5 * tie_mask.astype(self.dtype)
                )
                self._accumulate_grad(
                    self._unbroadcast(grad, self.shape)
                )

            if other.requires_grad:
                grad = out.grad * (
                    right_mask.astype(other.dtype)
                    + 0.5 * tie_mask.astype(other.dtype)
                )
                other._accumulate_grad(
                    other._unbroadcast(grad, other.shape)
                )

        out._backward = _backward
        return out

    def minimum(self, other):
        other = self._convert(other)

        out = Tensor(
            self.xp.minimum(self.data, other.data),
            requires_grad=self.requires_grad or other.requires_grad,
            device=self.device
        )

        out._prevs = tuple(
            t for t in (self, other) if t.requires_grad
        )

        def _backward():
            if out.grad is None:
                return

            left_mask = self.data < other.data
            right_mask = self.data > other.data
            tie_mask = self.data == other.data

            if self.requires_grad:
                grad = out.grad * (
                    left_mask.astype(self.dtype)
                    + 0.5 * tie_mask.astype(self.dtype)
                )
                self._accumulate_grad(
                    self._unbroadcast(grad, self.shape)
                )

            if other.requires_grad:
                grad = out.grad * (
                    right_mask.astype(other.dtype)
                    + 0.5 * tie_mask.astype(other.dtype)
                )
                other._accumulate_grad(
                    other._unbroadcast(grad, other.shape)
                )

        out._backward = _backward
        return out

    @staticmethod
    def where(condition, x, y):
        reference = x if isinstance(x, Tensor) else y

        if not isinstance(reference, Tensor):
            raise TypeError("At least one of x or y must be a Tensor.")

        x = reference._convert(x)
        y = reference._convert(y)
        condition = reference.xp.asarray(
            condition.data if isinstance(condition, Tensor) else condition,
            dtype=bool
        )

        out = Tensor(
            reference.xp.where(condition, x.data, y.data),
            requires_grad=x.requires_grad or y.requires_grad,
            device=reference.device
        )

        out._prevs = tuple(
            t for t in (x, y) if t.requires_grad
        )

        def _backward():
            if out.grad is None:
                return

            if x.requires_grad:
                grad = reference.xp.where(condition, out.grad, 0)
                x._accumulate_grad(x._unbroadcast(grad, x.shape))

            if y.requires_grad:
                grad = reference.xp.where(condition, 0, out.grad)
                y._accumulate_grad(y._unbroadcast(grad, y.shape))

        out._backward = _backward
        return out

    def softmax(self, axis=-1):
        shifted = self - self.max(axis=axis, keepdims=True)
        exp_values = shifted.exp()
        return exp_values / exp_values.sum(axis=axis, keepdims=True)

    def logsumexp(self, axis=None, keepdims=False):
        maximum = self.max(axis=axis, keepdims=True)
        result = maximum + (self - maximum).exp().sum(
            axis=axis,
            keepdims=True
        ).log()

        if not keepdims and axis is not None:
            axes = self._normalize_axis(axis, self.ndim)
            result = result.squeeze(axis=axes)

        return result

    def argmax(self, axis=None, keepdims=False):
        return Tensor(
            self.xp.argmax(self.data, axis=axis, keepdims=keepdims),
            requires_grad=False,
            device=self.device
        )

    def argmin(self, axis=None, keepdims=False):
        return Tensor(
            self.xp.argmin(self.data, axis=axis, keepdims=keepdims),
            requires_grad=False,
            device=self.device
        )

    def norm(self, p=2, axis=None, keepdims=False):
        if p == 2:
            return (self ** 2).sum(axis=axis, keepdims=keepdims).sqrt()

        if p == 1:
            return self.abs().sum(axis=axis, keepdims=keepdims)

        if p <= 0:
            raise ValueError("p must be positive.")

        return (self.abs() ** p).sum(
            axis=axis,
            keepdims=keepdims
        ) ** (1.0 / p)
