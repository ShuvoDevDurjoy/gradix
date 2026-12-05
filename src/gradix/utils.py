
def _validate_int_tuple(*dims, func_name = ''): 
    dims = tuple(dims)
    if len(dims) == 1 and isinstance(dims, (tuple, list)): 
        dims = tuple(dims[0])

    if any((not isinstance(d, int) or d < 0) for d in dims): 
        raise ValueError('Expected Positive int in : {func_name}')
    return dims


def _get_fan_in_and_fan_out(shape): 
    assert isinstance(shape, (tuple, list))

    if len(shape) < 2: 
        raise ValueError('Can not implement fan in and fan out for shape less than 2')
    fan_in = shape[1]
    fan_out = shape[0]

    receptive_field_size = 1

    if len(shape) > 2: 
        for s in shape[2:]: 
            receptive_field_size *= s
    fan_in *= receptive_field_size
    fan_out *= receptive_field_size

    return fan_in, fan_out


def visualize_computation_graph(*args, **kwargs):
    from .visualize import visualize_computation_graph as visualize
    return visualize(*args, **kwargs)


def visualize_module(*args, **kwargs):
    from .visualize import visualize_module as visualize
    return visualize(*args, **kwargs)
