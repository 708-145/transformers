import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

def main():
    parser = argparse.ArgumentParser(description="Run LLM inference.")
    parser.add_argument("-m", "--model", type=str, required=True, help="Model name or path")
    parser.add_argument("-p", "--prompt", type=str, required=True, help="Input prompt")
    args = parser.parse_args()

    model_id = args.model
    prompt = args.prompt

    print(f"Loading model: {model_id}")
    
    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None
        )
        if device == "cpu":
            model.to(device)
            
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Prepare input
    if tokenizer.chat_template:
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True)
        if hasattr(inputs, "input_ids"):
             inputs = inputs.input_ids
        inputs = inputs.to(model.device)
    else:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device).input_ids

    # Streamer for real-time output (optional but nice)
    streamer = TextStreamer(tokenizer, skip_prompt=True)

    print("\nGenerating response:\n" + "-"*20)
    
    # Generate
    with torch.no_grad():
        _ = model.generate(
            input_ids=inputs, 
            max_new_tokens=200, 
            streamer=streamer,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
    print("\n" + "-"*20 + "\nDone.")

if __name__ == "__main__":
    main()
