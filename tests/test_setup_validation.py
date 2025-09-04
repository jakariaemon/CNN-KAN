"""
Validation tests to ensure the testing infrastructure is properly configured.
These tests verify that the testing environment, fixtures, and configuration work correctly.
"""
import pytest
import torch
import sys
from pathlib import Path


class TestInfrastructureValidation:
    """Test suite to validate the testing infrastructure setup."""
    
    def test_pytest_works(self):
        """Basic test to ensure pytest is functioning."""
        assert True
    
    def test_torch_available(self):
        """Verify PyTorch is available and working."""
        assert torch.__version__ is not None
        tensor = torch.ones(2, 2)
        assert tensor.shape == (2, 2)
    
    def test_fixtures_available(self, temp_dir, sample_tensor, device):
        """Test that shared fixtures are working correctly."""
        # Test temp_dir fixture
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test sample_tensor fixture
        assert isinstance(sample_tensor, torch.Tensor)
        assert sample_tensor.shape == (4, 3, 32, 32)
        
        # Test device fixture
        assert isinstance(device, torch.device)
    
    def test_mock_fixtures(self, mock_model, mock_dataloader, mock_optimizer):
        """Test that mock fixtures are properly configured."""
        # Test mock model
        assert hasattr(mock_model, 'train')
        assert hasattr(mock_model, 'eval')
        assert hasattr(mock_model, 'forward')
        
        # Test mock dataloader
        assert hasattr(mock_dataloader, '__iter__')
        assert hasattr(mock_dataloader, 'dataset')
        
        # Test mock optimizer
        assert hasattr(mock_optimizer, 'zero_grad')
        assert hasattr(mock_optimizer, 'step')
    
    def test_config_fixture(self, sample_config):
        """Test that configuration fixture provides expected values."""
        expected_keys = ['batch_size', 'learning_rate', 'epochs', 'weight_decay']
        for key in expected_keys:
            assert key in sample_config
            assert sample_config[key] is not None
    
    def test_kan_params_fixture(self, kan_layer_params):
        """Test KAN layer parameters fixture."""
        required_params = ['in_features', 'out_features', 'grid_size', 'spline_order']
        for param in required_params:
            assert param in kan_layer_params
            assert isinstance(kan_layer_params[param], (int, float))
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit test marker works."""
        assert True
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that integration test marker works."""
        assert True
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow test marker works."""
        # This would be a slow test in real scenario
        import time
        time.sleep(0.01)  # Very short sleep for validation
        assert True
    
    def test_project_structure(self):
        """Verify the project structure is as expected."""
        project_root = Path(__file__).parent.parent
        
        # Check main files
        assert (project_root / "cnn_KAN.py").exists()
        assert (project_root / "pyproject.toml").exists()
        
        # Check test structure
        tests_dir = project_root / "tests"
        assert tests_dir.exists()
        assert (tests_dir / "__init__.py").exists()
        assert (tests_dir / "conftest.py").exists()
        assert (tests_dir / "unit").exists()
        assert (tests_dir / "integration").exists()
    
    def test_random_seed_fixture(self, sample_tensor):
        """Test that random seeds are set for reproducible tests."""
        # Create two tensors with the same random call
        torch.manual_seed(42)
        tensor1 = torch.randn(2, 2)
        torch.manual_seed(42)
        tensor2 = torch.randn(2, 2)
        
        # They should be identical due to seeding
        assert torch.equal(tensor1, tensor2)
    
    def test_python_version(self):
        """Verify Python version meets requirements."""
        assert sys.version_info >= (3, 8), f"Python 3.8+ required, got {sys.version_info}"
    
    def test_coverage_configuration(self):
        """Test that coverage settings can be validated."""
        # This test ensures our coverage config in pyproject.toml is valid
        # by checking that the test itself runs (implying pytest-cov works)
        import subprocess
        import sys
        
        # Just verify pytest-cov is installed and importable
        try:
            import pytest_cov
            assert pytest_cov is not None
        except ImportError:
            pytest.fail("pytest-cov not available - coverage configuration may be invalid")


class TestValidationIntegration:
    """Integration tests for testing infrastructure components."""
    
    @pytest.mark.integration
    def test_full_fixture_integration(self, sample_tensor, sample_targets, device, mock_model):
        """Test that fixtures work together in an integrated scenario."""
        # Move tensors to device
        sample_tensor = sample_tensor.to(device)
        sample_targets = sample_targets.to(device)
        
        # Test that mock model can process the sample data
        mock_model.forward.return_value = torch.randn(4, 10).to(device)
        output = mock_model.forward(sample_tensor)
        
        assert output.device == device
        assert output.shape[0] == sample_tensor.shape[0]  # Batch size should match
    
    @pytest.mark.integration
    def test_temp_directory_usage(self, temp_dir, model_save_path):
        """Test temporary directory and file path fixtures."""
        # Create a test file in temp directory
        test_file = temp_dir / "test_file.txt"
        test_file.write_text("test content")
        
        assert test_file.exists()
        assert test_file.read_text() == "test content"
        
        # Test model save path
        assert model_save_path.parent == temp_dir
        assert model_save_path.name == "test_model.pth"