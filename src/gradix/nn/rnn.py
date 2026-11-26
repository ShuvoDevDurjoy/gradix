from gradix.tensor import Tensor
from gradix.nn.functional import tanh
from gradix.nn.modules import Module
from gradix.init import uniform, zeros
from gradix import DEVICE


class RNNCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, device=DEVICE, name="rnn_cell"):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias
        self.name = name

        k = (1.0 / hidden_size) ** 0.5
        self.weight_ih = uniform((hidden_size, input_size), -k, k, device=device, name=f"{name}.w_ih").requires_grad_(True)
        self.weight_hh = uniform((hidden_size, hidden_size), -k, k, device=device, name=f"{name}.w_hh").requires_grad_(True)

        if bias:
            self.bias_ih = uniform((hidden_size,), -k, k, device=device, name=f"{name}.b_ih").requires_grad_(True)
            self.bias_hh = uniform((hidden_size,), -k, k, device=device, name=f"{name}.b_hh").requires_grad_(True)
        else:
            self.bias_ih = zeros(hidden_size, device=device, name=f"{name}.b_ih")
            self.bias_hh = zeros(hidden_size, device=device, name=f"{name}.b_hh")

    def parameters(self):
        params = [self.weight_ih, self.weight_hh]
        if self.bias:
            params.extend([self.bias_ih, self.bias_hh])
        return params

    def forward(self, x_t, h_prev):
        # x_t: (batch_size, input_size), h_prev: (batch_size, hidden_size)
        ih = x_t @ self.weight_ih.T + self.bias_ih
        hh = h_prev @ self.weight_hh.T + self.bias_hh
        return tanh(ih + hh)


class RNN(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, device=DEVICE):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.cells = [
            RNNCell(
                input_size if layer == 0 else hidden_size,
                hidden_size,
                bias=bias,
                device=device,
                name=f"layer_{layer}",
            )
            for layer in range(num_layers)
        ]

    def parameters(self):
        params = []
        for cell in self.cells:
            params.extend(cell.parameters())
        return params

    def forward(self, x, hx=None):
        batch_size, seq_len, _ = x.shape

        if hx is None:
            hx = zeros(self.num_layers, batch_size, self.hidden_size, device=x.device, name="h0")

        h_states = [hx[layer] for layer in range(self.num_layers)]
        outputs = []

        for t in range(seq_len):
            layer_input = x[:, t, :]
            for layer, cell in enumerate(self.cells):
                h_next = cell(layer_input, h_states[layer])
                h_states[layer] = h_next
                layer_input = h_next  
            outputs.append(layer_input) 

        out = Tensor.stack(outputs, axis=1)   
        hn = Tensor.stack(h_states, axis=0)   
        return out, hn