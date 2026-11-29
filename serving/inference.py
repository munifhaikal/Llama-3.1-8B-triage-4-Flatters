from pathlib import Path
from unsloth import FastLanguageModel

# Hugging Face repository containing the LoRA adapter
MODEL_ID = "munifhaikal/Llama-3.1-8B-triage-4-Flatters"

# Locate the original system prompt
PROJECT_DIR = Path(__file__).resolve().parent.parent
PROMPT_PATH = PROJECT_DIR / "data" / "system_prompt.txt"

system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

# Load the fine-tuned LoRA model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID, max_seq_length=512, load_in_4bit=True
)

# Enable inference mode
FastLanguageModel.for_inference(model)

# Get customer message
customer_message = input("Enter customer message: ")

# Construct conversation
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": customer_message},
]

# Tokenize input
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
).to(model.device)

# Generate prediction
outputs = model.generate(input_ids=inputs, max_new_tokens=64, do_sample=False)

# Decode generated response only
response = tokenizer.decode(outputs[0][inputs.shape[1] :], skip_special_tokens=True)

print("\nModel Response:")
print(response)
