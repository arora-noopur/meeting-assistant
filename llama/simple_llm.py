import torch
from transformers import pipeline

# 1. SET UP THE PIPELINE
# This is the easiest, high-level way to run the model.
# - 'model_id' is changed to the real Llama 3 8B Instruct model.
# - 'device_map="auto"' will automatically use your GPU if available.
# - 'torch_dtype' makes it run faster and use less memory.
try:
    pipe = pipeline(
        "text-generation",
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
except ImportError as e:
    print(f"Error: {e}")
    print("\n---")
    print("Run this command to install all required libraries:")
    print('pip install "transformers[torch]" accelerate')
    print("---")
    exit()

# 2. FORMAT THE PROMPT (Using Llama 3's Chat Template)
# Instruction models require a specific format. The pipeline
# handles this for us when we pass a list of messages.
messages = [
    {"role": "user", "content": "How to read a book effectively?"},
]

# 3. DEFINE GENERATION PARAMETERS
# These are your original params, just with standard Hugging Face names.
# Note: You MUST set 'do_sample=True' to use 'temperature'.
generation_args = {
    "max_new_tokens": 700,
    "temperature": 0.1,
    "do_sample": True,
}

# 4. RUN THE MODEL
# We pass the messages and parameters to the pipeline.
terminators = [
    pipe.tokenizer.eos_token_id,
    pipe.tokenizer.convert_tokens_to_ids("<|eot_id|>")
]

outputs = pipe(
    messages,
    eos_token_id=terminators,
    **generation_args
)

# 5. PRINT THE RESULT
# The output contains the full conversation. We just want the
# content of the last message, which is the assistant's reply.
print(outputs[0]["generated_text"][-1]["content"])