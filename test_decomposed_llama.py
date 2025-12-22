import torch
from transformers import LlamaConfig, LlamaModel
from transformers.modeling_utils import DecomposedLinear

# Define decomposed config with specific paths
decomposed_layers = {
    "model.layers.0.mlp.down_proj": 32,
    "model.layers.0.self_attn.q_proj": 16,
    "model.layers.1.mlp.down_proj": 32
}
config = LlamaConfig(
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2, # Need at least 2 layers
    num_attention_heads=4,
    decomposed_layers=decomposed_layers
)

# Instantiate model
print("Instantiating model with decomposed config...")
model = LlamaModel(config)

# Check layer 0 down_proj (Should be Decomposed)
layer0 = model.layers[0]
print(f"Checking Layer 0 MLP down_proj type: {type(layer0.mlp.down_proj)}")
assert isinstance(layer0.mlp.down_proj, DecomposedLinear)
assert layer0.mlp.down_proj.rank == 32

# Check layer 0 q_proj (Should be Decomposed)
print(f"Checking Layer 0 Attention q_proj type: {type(layer0.self_attn.q_proj)}")
assert isinstance(layer0.self_attn.q_proj, DecomposedLinear)
assert layer0.self_attn.q_proj.rank == 16

# Check layer 0 up_proj (Should be Normal Linear)
print(f"Checking Layer 0 MLP up_proj type: {type(layer0.mlp.up_proj)}")
assert isinstance(layer0.mlp.up_proj, torch.nn.Linear)

# Check layer 1 down_proj (Should be Decomposed)
layer1 = model.layers[1]
print(f"Checking Layer 1 MLP down_proj type: {type(layer1.mlp.down_proj)}")
assert isinstance(layer1.mlp.down_proj, DecomposedLinear)
assert layer1.mlp.down_proj.rank == 32

# Check layer 1 q_proj (Should be Normal Linear - not in config)
print(f"Checking Layer 1 Attention q_proj type: {type(layer1.self_attn.q_proj)}")
assert isinstance(layer1.self_attn.q_proj, torch.nn.Linear)


print("All checks passed!")