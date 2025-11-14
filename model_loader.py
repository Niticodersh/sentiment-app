import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

# Paths
ADAPTER_PATH = 'lora_adapter'
BASE_MODEL = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16  # Use float16 for smaller size; switch to float32 for CPU-only
)

def load_model():
    print('Loading tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    print('Loading BASE model (4-bit quantization)...')
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=3,  # Must match your LoRA training
        device_map='auto',  # 'auto' selects GPU if available
        quantization_config=bnb_config
    )

    print('Attaching LoRA adapter...')
    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH,
        device_map='auto'
    )

    model.eval()
    return tokenizer, model


def predict_sentiment(text, tokenizer, model):
    inputs = tokenizer(
        text, return_tensors='pt', truncation=True, padding=True
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    pred_id = torch.argmax(outputs.logits, dim=1).item()
    label_map = {
        0: 'Positive',
        1: 'Negative',
        2: 'Neutral',
    }
    return label_map[pred_id]
