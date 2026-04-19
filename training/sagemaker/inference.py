import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def model_fn(model_dir):
    """Load the merged model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    return {"model": model, "tokenizer": tokenizer}


def input_fn(request_body, content_type):
    """Parse the incoming request."""
    if content_type == "application/json":
        return json.loads(request_body)
    raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(data, model_dict):
    """Generate a response from the model."""
    model = model_dict["model"]
    tokenizer = model_dict["tokenizer"]
    parameters = data.get("parameters", {})

    max_new_tokens = parameters.get("max_new_tokens", 256)
    temperature = parameters.get("temperature", 0.1)
    do_sample = temperature > 0

    if "messages" in data:
        prompt = tokenizer.apply_chat_template(
            data["messages"], tokenize=False, add_generation_prompt=True
        )
    elif "inputs" in data:
        prompt = data["inputs"]
    else:
        raise ValueError("Request must contain 'messages' or 'inputs'")

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else None,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][prompt_length:]
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return {"generated_text": generated_text}


def output_fn(prediction, accept):
    """Serialize the prediction to JSON."""
    if accept == "application/json":
        return json.dumps(prediction), accept
    raise ValueError(f"Unsupported accept type: {accept}")
