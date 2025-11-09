import torch
import sys
sys.path.append("src")

from src.models.hybrid_vit import HybridVisionTransformer

print("Creating Hybrid ViT model...")
model = HybridVisionTransformer(
    backbone_name="efficientnet_b3",
    embed_dim=768,
    depth=6,
    num_heads=12
)

# Test forward pass
x = torch.randn(1, 3, 640, 640)
print(f"\nInput shape: {x.shape}")

bbox, conf = model(x)
print(f"BBox output: {bbox.shape}")
print(f"Confidence output: {conf.shape}")

print(f"\n✅ Model works! Total parameters: {sum(p.numel() for p in model.parameters()):,}")
