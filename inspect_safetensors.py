from safetensors import safe_open
import sys
import os

default_path = "SmolLM2-135M-Instruct-crm99-bnb4/model.safetensors"

if len(sys.argv) > 1:
    arg_path = sys.argv[1]
    # If user provided a directory, append model.safetensors
    if os.path.isdir(arg_path):
        model_path = os.path.join(arg_path, "model.safetensors")
    else:
        model_path = arg_path
else:
    model_path = default_path

print(f"Inspecting: {model_path}")

DTYPE_SIZES = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1
}

try:
    with safe_open(model_path, framework="pt", device="cpu") as f:
        keys = f.keys()
        print(f"Total keys: {len(keys)}")
        
        total_weights = 0
        total_bytes = 0
        
        for key in keys:
            tensor = f.get_slice(key)
            shape = tensor.get_shape()
            dtype = tensor.get_dtype()
            
            num_elements = 1
            for dim in shape:
                num_elements *= dim
                
            bytes_per_elem = DTYPE_SIZES.get(dtype, 1) # Default to 1 if unknown
            tensor_bytes = num_elements * bytes_per_elem
            
            total_weights += num_elements
            total_bytes += tensor_bytes
            
            print(f"{key:<60} | {str(shape):<20} | {dtype:<5} | {num_elements:>12,} | {tensor_bytes:>12,}")

        print("-" * 120)
        print(f"Total Weights (elements): {total_weights:,}")
        print(f"Total Bytes: {total_bytes:,} ({total_bytes / (1024**2):.2f} MB)")
        
        if total_weights > 0:
            avg_bpw = (total_bytes * 8) / total_weights
            print(f"Average BPW: {avg_bpw:.4f}")
        else:
            print("Average BPW: N/A")
            
except Exception as e:
    print(f"Error reading safetensors: {e}")
