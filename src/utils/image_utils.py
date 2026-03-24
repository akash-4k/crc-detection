"""
Image Utilities for Processing Medical Images
"""

from PIL import Image
from io import BytesIO
import numpy as np


def read_image(file_bytes):
    """Read image from bytes"""
    image = Image.open(BytesIO(file_bytes))
    return image


def validate_image_format(filename):
    """Validate image format"""
    allowed_extensions = ("jpeg", "jpg", "png", "tif", "tiff")
    extension = filename.split(".")[-1].lower()
    return extension in allowed_extensions


def resize_image(image, size=(150, 150)):
    """Resize image to specified size"""
    return image.resize(size)


def normalize_image(image_array):
    """Normalize image array to 0-1 range"""
    return image_array.astype(np.float32) / 255.0


def preprocess_for_cnn(image, target_size=(150, 150)):
    """Preprocess image for CNN model"""
    # Resize image
    processed_image = image.resize(target_size)
    
    # Convert to numpy array and normalize
    img_array = np.asarray(processed_image, dtype=np.float32) / 255
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def convert_to_rgb(image):
    """Convert image to RGB format"""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    return image


def get_image_info(image):
    """Get basic image information"""
    return {
        "size": image.size,
        "mode": image.mode,
        "format": image.format
    }


def create_thumbnail(image, size=(128, 128)):
    """Create thumbnail of image"""
    thumbnail = image.copy()
    thumbnail.thumbnail(size)
    return thumbnail
