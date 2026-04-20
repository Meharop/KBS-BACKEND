import sys
import json
import joblib

model = joblib.load('asthma_model.pkl')

def day_to_int(val):
    mapping = {'≤2 days/week': 0, '>2 days/week': 1, 'Daily': 2, 'Continuous': 3}
    return mapping.get(val, 0)

def night_to_int(val):
    mapping = {'None': 0, '1-2/month': 1, '1/week': 2, 'Nightly': 3}
    return mapping.get(val, 0)

def rel_to_int(val):
    mapping = {'≤2/week': 0, '>2/week': 1, 'Daily': 2, 'Multiple times/day': 3}
    return mapping.get(val, 0)

target_names = {
    0: 'INTERMITTENT ASTHMA',
    1: 'MILD PERSISTENT ASTHMA',
    2: 'MODERATE PERSISTENT ASTHMA',
    3: 'SEVERE PERSISTENT ASTHMA',
    4: '🚨 EMERGENCY — SEVERE ASTHMA ATTACK'
}

# The expected input is a JSON string passed via stdin
input_data = sys.stdin.read()
if input_data:
    try:
        data = json.loads(input_data)
        
        fev1 = float(data.get('fev1', 100))
        day = day_to_int(data.get('day', '≤2 days/week'))
        night = night_to_int(data.get('night', 'None'))
        rel = rel_to_int(data.get('rel', '≤2/week'))
        
        features = [[fev1, day, night, rel]]
        prediction = model.predict(features)[0]
        
        print(json.dumps({'severity': target_names[prediction], 'severityCode': int(prediction)}))
    except Exception as e:
        print(json.dumps({'error': str(e)}))
else:
    print(json.dumps({'error': 'No input provided'}))
