import pytest
import tempfile
import shutil
from pathlib import Path
import torch
import torch.nn as nn
from unittest.mock import Mock, MagicMock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_tensor():
    """Create a sample tensor for testing."""
    return torch.randn(4, 3, 32, 32)


@pytest.fixture
def sample_targets():
    """Create sample target labels."""
    return torch.randint(0, 10, (4,))


@pytest.fixture
def device():
    """Return the appropriate device for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    model = Mock(spec=nn.Module)
    model.train.return_value = None
    model.eval.return_value = None
    model.forward.return_value = torch.randn(4, 10)
    model.parameters.return_value = [torch.randn(10, 5, requires_grad=True)]
    return model


@pytest.fixture
def mock_dataloader():
    """Create a mock DataLoader for testing."""
    mock_loader = Mock()
    mock_loader.dataset = Mock()
    mock_loader.dataset.__len__ = Mock(return_value=1000)
    mock_loader.__iter__ = Mock(return_value=iter([
        (torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,)))
    ]))
    mock_loader.__len__ = Mock(return_value=250)
    return mock_loader


@pytest.fixture
def mock_optimizer():
    """Create a mock optimizer for testing."""
    optimizer = Mock()
    optimizer.zero_grad.return_value = None
    optimizer.step.return_value = None
    return optimizer


@pytest.fixture
def sample_config():
    """Create a sample configuration dictionary."""
    return {
        'batch_size': 32,
        'learning_rate': 0.001,
        'epochs': 10,
        'weight_decay': 1e-3,
        'grid_size': 5,
        'spline_order': 3
    }


@pytest.fixture
def kan_layer_params():
    """Sample parameters for KANLinear layer."""
    return {
        'in_features': 64,
        'out_features': 32,
        'grid_size': 5,
        'spline_order': 3,
        'scale_noise': 0.1,
        'scale_base': 1.0,
        'scale_spline': 1.0
    }


@pytest.fixture(autouse=True)
def set_random_seed():
    """Set random seeds for reproducible tests."""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)


@pytest.fixture
def mock_cifar_data():
    """Mock CIFAR-10 dataset for testing."""
    mock_data = Mock()
    mock_data.data = torch.randn(100, 3, 32, 32)
    mock_data.targets = torch.randint(0, 10, (100,))
    mock_data.__len__ = Mock(return_value=100)
    mock_data.__getitem__ = Mock(side_effect=lambda idx: (
        torch.randn(3, 32, 32), torch.randint(0, 10, (1,)).item()
    ))
    return mock_data


@pytest.fixture
def model_save_path(temp_dir):
    """Provide a temporary path for saving models."""
    return temp_dir / "test_model.pth"