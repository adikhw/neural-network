import numpy as np

from nn.activations import relu, relu_grad, sigmoid, softmax, tanh_grad


def test_sigmoid_zero_is_half():
    assert np.isclose(sigmoid(np.array(0.0)), 0.5)


def test_relu_and_its_gradient():
    a = relu(np.array([-2.0, 0.0, 3.0]))
    assert np.array_equal(a, [0, 0, 3])
    assert np.array_equal(relu_grad(a), [0, 0, 1])


def test_tanh_grad_is_one_at_zero():
    assert np.isclose(tanh_grad(np.array(0.0)), 1.0)


def test_softmax_rows_sum_to_one_even_with_big_values():
    out = softmax(np.array([[1000.0, 1001.0], [1.0, 2.0]]))
    assert np.allclose(out.sum(axis=1), 1.0)
    assert not np.isnan(out).any()