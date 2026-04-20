from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
# Enable CORS for the Netlify frontend
CORS(app)

# Load the ML model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'asthma_model.pkl')
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    print(f"Warning: Could not load model: {e}")
    model = None

def day_to_int(val):
    mapping = {'≤2 days/week': 0, '>2 days/week': 1, 'Daily': 2, 'Continuous': 3}
    return mapping.get(str(val), 0)

def night_to_int(val):
    mapping = {'None': 0, '1-2/month': 1, '1/week': 2, 'Nightly': 3}
    return mapping.get(str(val), 0)

def rel_to_int(val):
    mapping = {'≤2/week': 0, '>2/week': 1, 'Daily': 2, 'Multiple times/day': 3}
    return mapping.get(str(val), 0)

target_names = {
    0: 'INTERMITTENT ASTHMA',
    1: 'MILD PERSISTENT ASTHMA',
    2: 'MODERATE PERSISTENT ASTHMA',
    3: 'SEVERE PERSISTENT ASTHMA',
    4: '🚨 EMERGENCY — SEVERE ASTHMA ATTACK'
}

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"}), 200

@app.route('/api/diagnose', methods=['POST'])
def diagnose():
    if not model:
        return jsonify({'error': 'Machine learning model is not loaded.'}), 500
        
    try:
        data = request.json or {}
        
        # Parse inputs
        fev1 = float(data.get('fev1', 100))
        day = day_to_int(data.get('day', '≤2 days/week'))
        night = night_to_int(data.get('night', 'None'))
        rel = rel_to_int(data.get('rel', '≤2/week'))
        
        features = [[fev1, day, night, rel]]
        prediction = model.predict(features)[0]
        
        return jsonify({
            'severity': target_names.get(prediction, 'Unknown'),
            'severityCode': int(prediction)
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # 'host=0.0.0.0' makes it accessible on Render/network
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
