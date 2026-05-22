# models/predict.py

import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Get base directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Model paths using relative paths
CLASSIFICATION_MODEL_PATH = os.path.join(MODELS_DIR, 'Model m2.h5')
SEGMENTATION_MODEL_PATH = os.path.join(MODELS_DIR, 'brain_tumor_segmentation.h5')

# Load models once to avoid reloading every time
try:
    print(f"Loading classification model from: {CLASSIFICATION_MODEL_PATH}")
    cnn_model = load_model(CLASSIFICATION_MODEL_PATH)
    print("✅ Classification model loaded")
    
    print(f"Loading segmentation model from: {SEGMENTATION_MODEL_PATH}")
    unet_model = load_model(SEGMENTATION_MODEL_PATH)
    print("✅ Segmentation model loaded")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    raise

# Class names
CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# Model input sizes
CLASSIFICATION_IMG_SIZE = (224, 224)
SEGMENTATION_IMG_SIZE = (256, 256)

def preprocess_image(img_path, target_size=(128, 128)):
    img = cv2.imread(img_path)
    img = cv2.resize(img, target_size)
    img = img / 255.0
    return np.expand_dims(img, axis=0)

def classify_tumor(image_path):
    """
    Classify the type of brain tumor from MRI image.
    
    Args:
        image_path: Path to the MRI image
        
    Returns:
        Tumor type string
    """
    try:
        # Validate file
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Load and preprocess
        img = load_img(image_path, target_size=CLASSIFICATION_IMG_SIZE)
        img = img_to_array(img)
        img = img / 255.0  # Normalize
        img = np.expand_dims(img, axis=0)  # Add batch dimension

        # Predict
        preds = cnn_model.predict(img, verbose=0)
        class_index = np.argmax(preds)
        confidence = np.max(preds) * 100
        
        result = CLASS_NAMES[class_index]
        print(f"✅ Classification: {result} ({confidence:.2f}% confidence)")
        
        return result
        
    except Exception as e:
        print(f"❌ Error in classify_tumor: {e}")
        raise


def segment_tumor(image_path):
    """
    Segment tumor region from MRI image.
    
    Args:
        image_path: Path to the MRI image
        
    Returns:
        Path to the saved segmented image
    """
    try:
        # Validate file
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # U-Net input size
        target_size = SEGMENTATION_IMG_SIZE

        # Load and preprocess image
        img = load_img(image_path, target_size=target_size)
        img = img_to_array(img)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)  # shape: (1, 256, 256, 3)

        # Predict mask
        pred_mask = unet_model.predict(img, verbose=0)[0]

        # Convert prediction to binary mask
        if pred_mask.shape[-1] == 1:
            pred_mask = pred_mask[:, :, 0]

        binary_mask = (pred_mask > 0.5).astype(np.uint8) * 255

        # Convert mask to 3-channel
        binary_mask_rgb = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)

        # Load original image
        orig = cv2.imread(image_path)
        orig = cv2.resize(orig, target_size)

        # Create red overlay for tumor region
        red_overlay = orig.copy()
        red_overlay[binary_mask > 0] = [0, 0, 255]  # Red in BGR
        
        # Blend original and overlay
        overlay = cv2.addWeighted(orig, 0.7, red_overlay, 0.3, 0)

        # Save result using relative path
        filename = os.path.basename(image_path)
        save_dir = os.path.dirname(image_path)
        result_path = os.path.join(save_dir, 'segmented_' + filename)
        
        cv2.imwrite(result_path, overlay)
        print(f"✅ Saved segmented image at: {result_path}")
        print(f"✅ Segmentation file exists? {os.path.exists(result_path)}")

        return result_path
        
    except Exception as e:
        print(f"❌ Error in segment_tumor: {e}")
        raise
