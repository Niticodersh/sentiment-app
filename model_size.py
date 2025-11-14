import os
from model_loader import load_model

ADAPTER_PATH = "lora_adapter"

# ------------------------------------------------------
#  Utility: Folder size
# ------------------------------------------------------
def get_folder_size(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total += os.path.getsize(fp)
    return total

# ------------------------------------------------------
# 1) LoRA Adapter Size
# ------------------------------------------------------
def print_lora_size():
    size_bytes = get_folder_size(ADAPTER_PATH)
    print(f"\n📦 LoRA Adapter Size: {size_bytes/1024**2:.2f} MB")

# ------------------------------------------------------
# 2) Base + LoRA Model Parameter Count + Estimated Size
# ------------------------------------------------------
def print_model_size():
    print("\nLoading model via model_loader (4-bit)...")
    tokenizer, model = load_model()

    num_params = sum(p.numel() for p in model.parameters())
    # Estimate bytes per param based on dtype (4-bit quantization ~ 0.5 bytes)
    param_bytes = 0.5
    total_bytes = num_params * param_bytes

    size_mb = total_bytes / (1024**2)
    size_gb = total_bytes / (1024**3)

    print(f"🧠 Total Parameters (Base + LoRA merged): {num_params:,}")
    print(f"📦 Estimated Model Size (4-bit): {size_mb:.2f} MB ({size_gb:.2f} GB)")

# ------------------------------------------------------
# Main
# ------------------------------------------------------
if __name__ == "__main__":
    print("========== MODEL SIZE REPORT ==========")
    print_lora_size()
    print_model_size()
    print("\n========================================")
