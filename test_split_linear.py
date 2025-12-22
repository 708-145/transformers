
import torch
import torch.nn as nn
from transformers.modeling_utils import DecomposedLinear

def test_split_linear():
    in_features = 10
    out_features = 20
    rank = 5
    
    layer = DecomposedLinear(in_features, out_features, rank)
    print(f"DecomposedLinear created with A shape: {layer.lora_A.weight.shape}, B shape: {layer.lora_B.weight.shape}")
    
    x = torch.randn(2, in_features)
    y = layer(x)
    print(f"Output shape: {y.shape}")
    assert y.shape == (2, out_features)

if __name__ == "__main__":
    test_split_linear()
