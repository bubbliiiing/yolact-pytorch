"""Shared pytest fixtures for YOLACT testing."""
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock
import pytest
import torch
import numpy as np
from PIL import Image


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_image():
    """Create a sample PIL image for testing."""
    # Create a 100x100 RGB image with random colors
    array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    return Image.fromarray(array)


@pytest.fixture
def sample_torch_tensor():
    """Create a sample torch tensor for testing."""
    return torch.randn(1, 3, 100, 100)


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    model = Mock()
    model.eval.return_value = None
    model.train.return_value = None
    model.cuda.return_value = model
    model.cpu.return_value = model
    return model


@pytest.fixture
def sample_config():
    """Create a sample configuration dictionary."""
    return {
        'input_shape': [544, 544],
        'confidence': 0.5,
        'nms_iou': 0.3,
        'anchors_size': [24, 48, 96, 192, 384],
        'traditional_nms': True,
        'cuda': False
    }


@pytest.fixture
def mock_device():
    """Mock device for testing."""
    return Mock()


@pytest.fixture
def sample_classes():
    """Create sample class names."""
    return ['triangle', 'square', 'circle']


@pytest.fixture
def sample_class_file(temp_dir):
    """Create a temporary class file."""
    classes_path = temp_dir / "test_classes.txt"
    with open(classes_path, 'w') as f:
        f.write('triangle\nsquare\ncircle\n')
    return classes_path


@pytest.fixture
def sample_image_file(temp_dir, sample_image):
    """Create a temporary image file."""
    image_path = temp_dir / "test_image.jpg"
    sample_image.save(image_path)
    return image_path


@pytest.fixture
def mock_coco_annotation():
    """Create mock COCO annotation data."""
    return {
        'images': [
            {
                'id': 1,
                'file_name': 'test.jpg',
                'width': 100,
                'height': 100
            }
        ],
        'annotations': [
            {
                'id': 1,
                'image_id': 1,
                'category_id': 1,
                'bbox': [10, 10, 50, 50],
                'area': 2500,
                'segmentation': [[10, 10, 60, 10, 60, 60, 10, 60]],
                'iscrowd': 0
            }
        ],
        'categories': [
            {
                'id': 1,
                'name': 'triangle',
                'supercategory': 'shape'
            }
        ]
    }


@pytest.fixture
def mock_torch_device():
    """Mock torch device."""
    device_mock = Mock()
    device_mock.type = 'cpu'
    return device_mock


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible tests."""
    torch.manual_seed(42)
    np.random.seed(42)


@pytest.fixture
def mock_model_weights(temp_dir):
    """Create mock model weights file."""
    weights_path = temp_dir / "test_weights.pth"
    # Create a dummy state dict
    dummy_state = {'layer1.weight': torch.randn(10, 5)}
    torch.save(dummy_state, weights_path)
    return weights_path