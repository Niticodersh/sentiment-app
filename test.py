from model_loader import load_model, predict_sentiment

# ----------------------------------------------------
# Load tokenizer + model
# ----------------------------------------------------
tokenizer, model = load_model()

# ----------------------------------------------------
# Test sentence
# ----------------------------------------------------
text = 'The product is amazing but delivery was slow.'

prediction = predict_sentiment(text, tokenizer, model)

print('Input Text:', text)
print('Predicted Sentiment:', prediction)
