import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaModel, BitsAndBytesConfig
from transformers.modeling_utils import DecomposedLinear
from transformers.integrations import replace_with_bnb_linear

# Check if bnb is available
try:
    import bitsandbytes as bnb
    print(f"bitsandbytes version: {bnb.__version__}")
except ImportError:
    print("bitsandbytes not installed, skipping test.")
    exit(0)

# Define decomposed config
decomposed_layers = {
    "model.layers.0.mlp.down_proj": 32,
}
config = LlamaConfig(
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=1,
    num_attention_heads=4,
    decomposed_layers=decomposed_layers
)

# Define quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

print("Instantiating model...")
# Initialize on CPU first
model = LlamaModel(config)

print("Checking structure before quantization...")
layer0_mlp = model.layers[0].mlp
down_proj = layer0_mlp.down_proj
assert isinstance(down_proj, DecomposedLinear)
assert isinstance(down_proj.lora_A, nn.Linear)
assert isinstance(down_proj.lora_B, nn.Linear)
print("Structure verified.")

print("Applying quantization...")
# Simulating what AutoModel.from_pretrained does internally
model = replace_with_bnb_linear(
    model, 
    modules_to_not_convert=[], 
    quantization_config=bnb_config
)

print("Checking structure after quantization...")
layer0_mlp = model.layers[0].mlp
down_proj = layer0_mlp.down_proj

print(f"down_proj type: {type(down_proj)}")
# The container should still be DecomposedLinear
assert isinstance(down_proj, DecomposedLinear)

print(f"down_proj.lora_A type: {type(down_proj.lora_A)}")
print(f"down_proj.lora_B type: {type(down_proj.lora_B)}")

from bitsandbytes.nn import Linear4bit

if isinstance(down_proj.lora_A, Linear4bit) and isinstance(down_proj.lora_B, Linear4bit):
    print("SUCCESS: Both internal layers converted to Linear4bit.")
else:
    print("FAILURE: Internal layers not converted.")
    exit(1)

# Check other layers (should also be converted if they are Linear)
gate_proj = layer0_mlp.gate_proj
print(f"gate_proj type: {type(gate_proj)}")
assert isinstance(gate_proj, Linear4bit)

print("Test passed!")
