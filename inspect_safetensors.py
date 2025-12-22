from safetensors import safe_open
import sys

model_path = "SmolLM2-135M-Instruct-crm99-bnb4/model.safetensors"

try:
    with safe_open(model_path, framework="pt", device="cpu") as f:
        keys = f.keys()
        print(f"Total keys: {len(keys)}")
        for key in keys:
            # Print a few examples or interesting ones
            tensor = f.get_slice(key)
            print(f"{key}: {tensor.get_shape()} dtype={tensor.get_dtype()}")
            
except Exception as e:
    print(f"Error reading safetensors: {e}")
