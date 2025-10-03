from pathlib import Path
import torch
from PIL import Image

# Import necessary functions from art_infer.py
from art_infer import load_weights, predict_batch, pick_device, make_transform

# Choose device
device = pick_device()

# Path to your weights
weights_path = Path(__file__).parent / "art_classifier.pth"

# Load model
model, idx_to_label = load_weights(weights_path, arch="auto", device=device)

def predict_image(image: Image.Image, topk: int = 5):
    """
    Run a single image prediction and return top-k indices and probabilities.
    
    Returns:
        indices: List[int] - indices of top-k predicted classes
        probs: List[float] - corresponding probabilities
    """
    # Ensure the image is in a batch
    probs_tensor = predict_batch(model, [image], device=device)  # shape: [1, num_classes]
    
    # Get top-k predictions
    topk = min(topk, probs_tensor.shape[1])
    values, indices = torch.topk(probs_tensor, k=topk, dim=1)
    
    # Convert to lists
    values = values[0].tolist()
    indices = indices[0].tolist()
    
    return indices, values
