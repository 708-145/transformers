# Native Transformers Support for Decomposed (CRM) Models - Specification

## Overview
This specification details the implementation of **Option A (Configuration-based)** to natively support models with decomposed linear layers (CRM format) in Hugging Face `transformers`. This approach uses a configuration field to explicitly define which layers are decomposed into `lora_A` and `lora_B` matrices.

## 1. Configuration Changes

### `PretrainedConfig` / `LlamaConfig`
Add a new attribute `decomposed_layers` to the model configuration class.

- **Name:** `decomposed_layers`
- **Type:** `Dict[str, int]`
- **Description:** A dictionary mapping module names to their decomposition rank. The keys should be the relative path of the module within the model (matching the state dict hierarchy).
- **Default:** `None` or `{}`

**Example `config.json` snippet:**
```json
{
  "model_type": "llama",
  "hidden_size": 4096,
  "decomposed_layers": {
    "model.layers.0.mlp.down_proj": 32,
    "model.layers.0.self_attn.q_proj": 16,
    "model.layers.1.mlp.down_proj": 32
  }
}
```

## 2. New Layer Module: `DecomposedLinear`

Implement a new `nn.Module` to handle the split computation. This module should reside in a utility file (e.g., `src/transformers/modeling_utils.py` or `src/transformers/models/llama/modeling_llama.py`) to be reusable.

```python
import torch.nn as nn

class DecomposedLinear(nn.Module):
    def __init__(self, in_features, out_features, rank, bias=False, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        
        # lora_A: [rank, in] -> Linear(in, rank)
        self.lora_A = nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)
        
        # lora_B: [out, rank] -> Linear(rank, out)
        self.lora_B = nn.Linear(rank, out_features, bias=bias, device=device, dtype=dtype)

    def forward(self, x):
        # x: [batch, ..., in]
        x = self.lora_A(x)
        x = self.lora_B(x)
        return x
```

## 3. Modeling Changes (e.g., `LlamaModel`)

Modify the instantiation logic in the model's submodules (e.g., `LlamaAttention`, `LlamaMLP`, `LlamaDecoderLayer`) to check `config.decomposed_layers` before creating linear layers.

**Implementation Strategy:**
Instead of hardcoding checks for every layer, we can create a helper function or use the module path. Since the config uses specific paths (e.g., `model.layers.0.mlp.down_proj`), the instantiation logic inside `LlamaMLP` needs to know its own "path" or index. 

However, `transformers` models usually pass `layer_idx` to decoder layers.

**Revised Logic for `LlamaMLP`:**
The `LlamaMLP` initialization typically doesn't know its absolute path. To support specific layer targeting, we might need to rely on the standard naming convention or pass more context. 

*Simpler Approach for initial implementation:* 
If `decomposed_layers` is used, we assume the keys align with the module structure. 
However, checking `config.decomposed_layers["model.layers.{layer_idx}.mlp.down_proj"]` inside `LlamaMLP` requires `layer_idx` to be passed to it.

**Update `LlamaDecoderLayer`:**
```python
class LlamaDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        
        # Pass layer_idx and config to sub-modules
        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)
        self.mlp = LlamaMLP(config=config, layer_idx=layer_idx)
        ...
```

**Update `LlamaMLP`:**
```python
class LlamaMLP(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        # ... existing setup ...
        
        # Construct expected keys for this layer
        # Note: This assumes standard model structure.
        prefix = f"model.layers.{layer_idx}.mlp" if layer_idx is not None else ""
        
        def get_layer(name, in_dim, out_dim, bias=False):
            key = f"{prefix}.{name}"
            if config.decomposed_layers and key in config.decomposed_layers:
                rank = config.decomposed_layers[key]
                return DecomposedLinear(in_dim, out_dim, rank, bias=bias)
            return nn.Linear(in_dim, out_dim, bias=bias)

        self.gate_proj = get_layer("gate_proj", self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = get_layer("up_proj", self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = get_layer("down_proj", self.intermediate_size, self.hidden_size, bias=False)
```

## 4. `AutoModel` and `state_dict` Mapping

The default `AutoModel` loading mechanism relies on matching `state_dict` keys to model parameter names.

- **Standard `nn.Linear`:** expects keys `weight` (and optionally `bias`).
- **`DecomposedLinear`:** expects keys `lora_A.weight`, `lora_B.weight` (and `lora_B.bias` if bias exists).

Since the CRM model format already provides weights named `...lora_A.weight` and `...lora_B.weight`, **no custom state_dict mapping logic is required** if the model structure (step 3) matches the config. The default `load_state_dict` will automatically place the weights into the `lora_A` and `lora_B` sub-modules of `DecomposedLinear`.

## 5. BitsAndBytes Integration

`BitsAndBytesConfig` works by replacing `nn.Linear` layers with `Linear4bit` or `Linear8bitLt`.
- Because `DecomposedLinear` is composed of two standard `nn.Linear` layers (`lora_A` and `lora_B`), `bitsandbytes` (via `replace_with_bnb_linear`) will automatically traverse into `DecomposedLinear` and quantize both sub-layers.
- **Result:** We get a 4-bit quantized `lora_A` and a 4-bit quantized `lora_B`.
- **Constraint:** Ensure `DecomposedLinear` is not in the `modules_to_not_convert` list, but its internal `nn.Linear`s are processed. This is the default behavior for custom modules calling standard primitives.

## Summary of Work
1.  **Config:** Update `LlamaConfig` to include `decomposed_layers`.
2.  **Module:** Add `DecomposedLinear` class.
3.  **Model:** Update `LlamaMLP`, `LlamaAttention`, etc., to conditionally use `DecomposedLinear` based on the config and `layer_idx`.
4.  **Verify:** Ensure `layer_idx` is correctly propagated to all sub-modules that need it.