import numpy as np
from PIL import Image
import io

def preprocess_image(image_bytes, target_size=(28, 28)):
    """
    Load image from bytes, convert to RGB, resize, and normalize to [0,1].
    Returns:
        flat_array: shape (1, 2352) for classical ML/PCA
        cnn_array: shape (1, 28, 28, 3) for CNN
    """
    # Load image from bytes
    image = Image.open(io.BytesIO(image_bytes))
    
    # Convert to RGB
    image = image.convert('RGB')
    
    # Resize
    image = image.resize(target_size, Image.Resampling.LANCZOS)
    
    # Convert to numpy array and normalize
    img_array = np.array(image, dtype=np.float32) / 255.0
    
    # Flat array for classical ML (PCA expects shape (1, 2352))
    flat_array = img_array.flatten().reshape(1, -1)
    
    # Reshaped array for CNN (expects shape (1, 28, 28, 3))
    cnn_array = img_array.reshape(1, target_size[0], target_size[1], 3)
    
    return flat_array, cnn_array
