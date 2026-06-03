from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis"
)

result = classifier(
    "I am very happy today"
)

print(result)
