import numpy as np
import pytest
from mse_loss import MSELoss


def test_mse_loss_full_cycle():
    prediction = np.array([[1.0, 2.0, 3.0]])
    target = np.array([[1.5, 2.5, 3.5]])

    loss_fn = MSELoss()
    loss_obj = loss_fn(prediction, target)

    assert loss_obj is loss_fn

    expected_mse = np.mean((prediction - target) ** 2)  
    assert loss_fn.item() == pytest.approx(expected_mse, abs=1e-10)
    assert loss_fn.item() > 0.0

    n = prediction.size
    expected_grad = 2 * (prediction - target) / n
    grad = loss_fn.backward()
    np.testing.assert_array_almost_equal(grad, expected_grad)

    assert np.all(grad < 0)

    assert grad.shape == prediction.shape
