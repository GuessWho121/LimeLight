import os

# Define the root of your dataset based on your screenshot
base_path = os.path.join("data", "lol_dataset")

# The splits we need to check
splits = {
    "Training (Low)": os.path.join(base_path, "our485", "low"),
    "Training (High)": os.path.join(base_path, "our485", "high"),
    "Validation (Low)": os.path.join(base_path, "eval15", "low"),
    "Validation (High)": os.path.join(base_path, "eval15", "high")
}

print("--- Folder Structure Verification ---")
all_clear = True

for description, path in splits.items():
    if os.path.exists(path):
        file_count = len([f for f in os.listdir(path) if f.endswith(('.png', '.jpg', '.jpeg'))])
        print(f"✅ {description}: Found {file_count} images at '{path}'")
        if file_count == 0:
            print(f"   ⚠️ Warning: Folder is empty!")
            all_clear = False
    else:
        print(f"❌ {description}: NOT FOUND at '{path}'")
        all_clear = False

if all_clear:
    print("\n🚀 Everything looks good! You are ready to start training.")
else:
    print("\n🛠️ Please fix the paths above before running train.py.")
    print(f"Current Working Directory: {os.getcwd()}")