from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import json

# ── Load FAQ data ──────────────────────────────────────
with open('data/faq.json', 'r') as f:
    faq = json.load(f)

questions = [item['question'] for item in faq]
answers   = [item['answer']   for item in faq]

print("✓ FAQ loaded:", len(questions), "questions")

# ── Load model ─────────────────────────────────────────
# all-MiniLM-L6-v2 converts sentences to 384 numbers
# sentences with similar meaning get similar numbers
# this is how chatbot understands meaning not just words

print("Loading model... (first time downloads ~90MB)")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✓ Model loaded!")

# ── Encode all FAQ questions ───────────────────────────
# convert every question to a vector of numbers
print("Encoding questions...")
question_embeddings = model.encode(questions)
print("✓ Questions encoded:", question_embeddings.shape)

# ── Find best answer ───────────────────────────────────
def get_answer(user_input, threshold=0.4):
    # encode user question
    user_embedding = model.encode([user_input])
    
    # compare with all FAQ questions using cosine similarity
    similarities = cosine_similarity(
        user_embedding, question_embeddings)[0]
    
    # find most similar question
    best_idx   = np.argmax(similarities)
    best_score = similarities[best_idx]
    
    if best_score >= threshold:
        return {
            'answer':     answers[best_idx],
            'matched_q':  questions[best_idx],
            'confidence': round(float(best_score) * 100, 1)
        }
    else:
        return {
            'answer':     "I am not sure about that. Try asking about machine learning, deep learning or Python.",
            'matched_q':  "No match found",
            'confidence': 0.0
        }

# ── Test in terminal ───────────────────────────────────
print("\n" + "="*50)
print("CHATBOT TEST:")
print("="*50)

test_questions = [
    "What is ML?",
    "Tell me about neural networks",
    "How does dropout work?",
    "What is overfitting in AI?",
    "Hi there!",
    "What is the capital of France?"  # out of scope
]

for q in test_questions:
    result = get_answer(q)
    print(f"\nQ: {q}")
    print(f"A: {result['answer']}")
    print(f"Matched: {result['matched_q']}")
    print(f"Confidence: {result['confidence']}%")

print("\n✓ Chatbot working!")