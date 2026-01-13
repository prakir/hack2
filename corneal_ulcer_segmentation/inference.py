#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Simple inference script for corneal ulcer segmentation.
Usage: python inference.py --image path/to/image.jpg --output path/to/output.png
"""

import os
import argparse
import torch
import cv2
import numpy as np
from collections import OrderedDict

# Add src to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from models.unet import UNet


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def load_model(weights_path, device):
    """Load the trained model."""
    model = UNet(input_channels=3)

    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint['state_dict']

    # Remove 'module.' prefix if present
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    return model


def preprocess_image(image_path):
    """Preprocess an image for inference."""
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    original_shape = img.shape[:2]

    # Pad to square
    s = max(img.shape[0], img.shape[1])
    padded = np.zeros((s, s, 3), np.uint8)

    if img.shape[1] > img.shape[0]:
        offset = (img.shape[1] - img.shape[0]) // 2
        padded[offset:offset + img.shape[0], :, :] = img
    else:
        offset = (img.shape[0] - img.shape[1]) // 2
        padded[:, offset:offset + img.shape[1], :] = img

    # Resize to 1024x1024
    resized = cv2.resize(padded, (1024, 1024), interpolation=cv2.INTER_CUBIC)

    # Convert to tensor and normalize
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    tensor = (tensor - 0.5) / 0.5  # Normalize to [-1, 1]
    tensor = tensor.unsqueeze(0)  # Add batch dimension

    return tensor, original_shape, s


def postprocess_output(output, original_shape, padded_size):
    """Convert model output to binary mask."""
    # Get class 1 (ulcer) prediction
    pred = output[0, 1].cpu().numpy()

    # Threshold
    binary = (pred > 0.5).astype(np.uint8) * 255

    # Resize back to padded size
    binary = cv2.resize(binary, (padded_size, padded_size), interpolation=cv2.INTER_NEAREST)

    # Crop to original shape
    h, w = original_shape
    if w > h:
        offset = (w - h) // 2
        binary = binary[offset:offset + h, :]
    else:
        offset = (h - w) // 2
        binary = binary[:, offset:offset + w]

    return binary


def main():
    parser = argparse.ArgumentParser(description='Corneal Ulcer Segmentation Inference')
    parser.add_argument('--image', required=True, help='Path to input image')
    parser.add_argument('--output', default='segmentation.png', help='Path to output mask')
    parser.add_argument('--weights', default='weights/model_best_0.pth.tar',
                        help='Path to model weights')
    parser.add_argument('--overlay', action='store_true',
                        help='Save overlay visualization')
    args = parser.parse_args()

    # Get device
    device = get_device()
    print(f"Using device: {device}")

    # Load model
    weights_path = os.path.join(os.path.dirname(__file__), args.weights)
    print(f"Loading model from: {weights_path}")
    model = load_model(weights_path, device)

    # Preprocess
    print(f"Processing image: {args.image}")
    tensor, original_shape, padded_size = preprocess_image(args.image)
    tensor = tensor.to(device)

    # Inference
    with torch.no_grad():
        output = model(tensor, inference=True)

    # Postprocess
    mask = postprocess_output(output, original_shape, padded_size)

    # Save result
    cv2.imwrite(args.output, mask)
    print(f"Segmentation mask saved to: {args.output}")

    # Optional: save overlay
    if args.overlay:
        img = cv2.imread(args.image)
        overlay = img.copy()
        overlay[mask > 0] = [0, 255, 0]  # Green overlay
        blended = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
        overlay_path = args.output.replace('.png', '_overlay.png')
        cv2.imwrite(overlay_path, blended)
        print(f"Overlay saved to: {overlay_path}")


if __name__ == '__main__':
    main()
