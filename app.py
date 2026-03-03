from flask import Flask, request, render_template, jsonify
import joblib

app = Flask(__name__)

# Load model and vectorizer
try:
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    model_loaded = True
except Exception as e:
    print(f"Error loading model: {e}")
    model_loaded = False

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model_loaded:
        return jsonify({'error': 'Model not loaded properly.'}), 500
    
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided.'}), 400
    
    text = data['text'].strip()
    if not text:
        return jsonify({'error': 'Empty text provided.'}), 400
    
    # Predict
    text_vectorized = vectorizer.transform([text])
    prediction = model.predict(text_vectorized)[0]
    
    # 1 for True, 0 for Fake
    result = "Real News" if prediction == 1 else "Fake News"
    
    return jsonify({
        'prediction': result
    })

if __name__ == '__main__':
    # Run the app locally
    app.run(debug=True, host='0.0.0.0', port=5000)
