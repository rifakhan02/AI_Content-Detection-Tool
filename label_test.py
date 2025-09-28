from transformers import pipeline

clf = pipeline("text-classification", model="roberta-base-openai-detector")

print("\n--- Test Outputs ---")
print("Sentence 1:", clf("This is a random sentence."))
print("Sentence 2:", clf("AI generates repetitive and uniform sentences."))
