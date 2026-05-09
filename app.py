from flask import Flask, render_template, request, jsonify
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import json

app = Flask(__name__)

with open('data/faq.json', 'r') as f:
    faq = json.load(f)

questions = [item['question'] for item in faq]
answers   = [item['answer']   for item in faq]

print("Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
question_embeddings = model.encode(questions)
print("✓ Chatbot ready!")

def get_answer(user_input, threshold=0.4):
    user_embedding = model.encode([user_input])
    similarities   = cosine_similarity(
        user_embedding, question_embeddings)[0]
    best_idx   = np.argmax(similarities)
    best_score = similarities[best_idx]
    if best_score >= threshold:
        return {
            'answer':     answers[best_idx],
            'confidence': round(float(best_score) * 100, 1)
        }
    return {
        'answer':     "I am not sure about that. Try asking about machine learning or Python.",
        'confidence': 0.0
    }

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message', '')
    result       = get_answer(user_message)
    return jsonify({
        'response':   result['answer'],
        'confidence': result['confidence']
    })

if __name__ == '__main__':
    app.run(debug=True)