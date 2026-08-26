"""Phase G verification: test cv_pipeline with trained model using training-distribution images"""
import numpy as np
import random
from PIL import Image
from pathlib import Path
from src.vision.cv_pipeline import analyze_image

random.seed(99)
np.random.seed(99)

# Create a flood image matching training distribution (blue gradient with noise)
flood_img = np.zeros((224, 224, 3), dtype=np.uint8)
for row in range(224):
    fade = row / 224
    r = int(np.clip(30 + fade * 40, 0, 255))
    g = int(np.clip(50 + fade * 30, 0, 255))
    b = int(np.clip(180 - fade * 30, 0, 255))
    flood_img[row, :, 0] = r
    flood_img[row, :, 1] = g
    flood_img[row, :, 2] = b
noise = np.random.randint(-20, 20, flood_img.shape).astype(np.int16)
flood_img = np.clip(flood_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
Image.fromarray(flood_img).save("tests/test_flood.jpg")

# Create no_flood image matching training distribution (brown earth tone with noise)
normal_img = np.zeros((224, 224, 3), dtype=np.uint8)
for row in range(224):
    r = int(np.clip(140 + np.random.normal(0, 25), 0, 255))
    g = int(np.clip(100 + np.random.normal(0, 25), 0, 255))
    b = int(np.clip(60 + np.random.normal(0, 25), 0, 255))
    normal_img[row, :, 0] = r
    normal_img[row, :, 1] = g
    normal_img[row, :, 2] = b
noise2 = np.random.randint(-15, 15, normal_img.shape).astype(np.int16)
normal_img = np.clip(normal_img.astype(np.int16) + noise2, 0, 255).astype(np.uint8)
Image.fromarray(normal_img).save("tests/test_normal.jpg")

# Test flood image
res_flood = analyze_image("tests/test_flood.jpg")
print(f"FLOOD image: flood_prob={res_flood['flood_probability']:.3f} detected={res_flood['is_flood_detected']} method={res_flood.get('method','?')}")

# Test normal image
res_normal = analyze_image("tests/test_normal.jpg")
print(f"NORMAL image: flood_prob={res_normal['flood_probability']:.3f} detected={res_normal['is_flood_detected']} method={res_normal.get('method','?')}")

# Test non-existent path (graceful fallback)
res_missing = analyze_image("data/raw/nonexistent.jpg")
print(f"MISSING image: method={res_missing.get('method','?')}")

import os
os.remove("tests/test_flood.jpg")
os.remove("tests/test_normal.jpg")

# Key verifications
assert "trained" in res_flood.get("method", ""), f"Expected trained model method, got {res_flood.get('method')}"
assert "trained" in res_normal.get("method", ""), f"Expected trained model method, got {res_normal.get('method')}"
assert res_missing.get("method") == "simulated_baseline"
assert res_flood["flood_probability"] > res_normal["flood_probability"], \
    f"Flood prob {res_flood['flood_probability']:.3f} should be > normal {res_normal['flood_probability']:.3f}"

print(f"\nFlood prob ({res_flood['flood_probability']:.3f}) > Normal prob ({res_normal['flood_probability']:.3f}): CORRECT ordering")
print("Phase G: CV pipeline verification PASSED")
