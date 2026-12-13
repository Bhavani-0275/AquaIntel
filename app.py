from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import json
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, 'model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

with open(os.path.join(BASE_DIR, 'stats.json'), 'r') as f:
    meta = json.load(f)

with open(os.path.join(BASE_DIR, 'feature_importance.json'), 'r') as f:
    feature_importance = json.load(f)

FEATURES = meta['features']
STATS = meta['stats']
MODEL_ACCURACY = meta['accuracy']

FEATURE_INFO = {
    'pH': {
        'unit': '', 'safe_min': 6.5, 'safe_max': 8.5, 'icon': '⚗️',
        'desc': 'Measure of acidity/alkalinity',
        'te_name': 'pH (ఆమ్లత్వం)',
        'te_safe': 'సురక్షిత విలువ: 6.5 నుండి 8.5',
        'te_danger': 'తక్కువైతే నీళ్ళు చాలా acidic అవుతాయి — పైపులు damage అవుతాయి, తాగితే stomach problems వస్తాయి. ఎక్కువైతే alkaline అవుతాయి — skin irritation కలిగిస్తాయి.',
    },
    'Hardness': {
        'unit': 'mg/L', 'safe_min': 60, 'safe_max': 300, 'icon': '🪨',
        'desc': 'Calcium & magnesium content',
        'te_name': 'Hardness (కాఠిన్యత)',
        'te_safe': 'సురక్షిత విలువ: 60 నుండి 300 mg/L',
        'te_danger': 'ఎక్కువైతే నీళ్ళు "hard" అవుతాయి — పాత్రలలో తెల్లని scale అంటుకుంటుంది, చర్మం పొడిబారుతుంది, kidney stones వచ్చే chance ఉంటుంది.',
    },
    'Solids': {
        'unit': 'mg/L', 'safe_min': 0, 'safe_max': 50000, 'icon': '🧪',
        'desc': 'Total dissolved solids',
        'te_name': 'TDS (కరిగిన పదార్థాలు)',
        'te_safe': 'సురక్షిత విలువ: 500 mg/L కంటే తక్కువ (drinking water కి)',
        'te_danger': 'ఎక్కువైతే నీళ్ళలో లవణాలు, లోహాలు ఎక్కువగా ఉంటాయి — చేదుగా లేదా salty గా taste అవుతాయి, kidney మీద pressure పెరుగుతుంది.',
    },
    'Chloramines': {
        'unit': 'ppm', 'safe_min': 0, 'safe_max': 8, 'icon': '🧫',
        'desc': 'Disinfectant levels',
        'te_name': 'Chloramines (క్లోరమైన్లు)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 8 ppm',
        'te_danger': 'ఇవి నీటిని శుభ్రం చేయడానికి వాడతారు. కానీ ఎక్కువైతే తలనొప్పి, వాంతులు, శ్వాస సమస్యలు వస్తాయి.',
    },
    'Sulfate': {
        'unit': 'mg/L', 'safe_min': 0, 'safe_max': 400, 'icon': '🔬',
        'desc': 'Sulfate concentration',
        'te_name': 'Sulfate (సల్ఫేట్)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 400 mg/L',
        'te_danger': 'ఎక్కువైతే దస్తులు (diarrhea) వస్తాయి, పొట్ట నొప్పి కలుగుతుంది. పిల్లలకి చాలా dangerous.',
    },
    'Conductivity': {
        'unit': 'μS/cm', 'safe_min': 0, 'safe_max': 600, 'icon': '⚡',
        'desc': 'Electrical conductivity',
        'te_name': 'Conductivity (విద్యుత్ వాహకత)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 600 μS/cm',
        'te_danger': 'ఎక్కువైతే నీళ్ళలో ఎక్కువ ions (లవణాలు, లోహాలు) ఉన్నాయని అర్థం — నీళ్ళు తాగడానికి పనికిరావు.',
    },
    'Organic_Carbon': {
        'unit': 'ppm', 'safe_min': 0, 'safe_max': 20, 'icon': '🌿',
        'desc': 'Total organic carbon',
        'te_name': 'Organic Carbon (సేంద్రీయ కర్బనం)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 20 ppm',
        'te_danger': 'ఎక్కువైతే నీళ్ళలో organic pollutants (పురుగుమందులు, కర్బన వ్యర్థాలు) ఉన్నాయని అర్థం. Bacteria పెరగడానికి ఇవి దోహదం చేస్తాయి.',
    },
    'Trihalomethanes': {
        'unit': 'μg/L', 'safe_min': 0, 'safe_max': 80, 'icon': '⚠️',
        'desc': 'Chlorination by-products',
        'te_name': 'Trihalomethanes (THMs)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 80 μg/L',
        'te_danger': '⚠️ చాలా ప్రమాదకరం! ఇవి నీటిని chlorinate చేసినప్పుడు వచ్చే by-products. దీర్ఘకాలం తాగితే cancer వచ్చే ప్రమాదం ఉంది. గర్భిణీ స్త్రీలకు చాలా హానికరం.',
    },
    'Turbidity': {
        'unit': 'NTU', 'safe_min': 0, 'safe_max': 5, 'icon': '🌊',
        'desc': 'Water clarity measure',
        'te_name': 'Turbidity (నీటి తెలివిడి)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 5 NTU',
        'te_danger': 'నీళ్ళు muddy లేదా cloudy గా కనిపిస్తే turbidity ఎక్కువ అని అర్థం. Bacteria, viruses దాగుంటాయి — కలరా, టైఫాయిడ్ వంటి జబ్బులు వస్తాయి.',
    },
    'Nitrates': {
        'unit': 'mg/L', 'safe_min': 0, 'safe_max': 10, 'icon': '🌱',
        'desc': 'Nitrate concentration',
        'te_name': 'Nitrates (నైట్రేట్లు)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 10 mg/L',
        'te_danger': '⚠️ పసిపిల్లలకు చాలా ప్రమాదం! 6 నెలల లోపు పిల్లలకు "Blue Baby Syndrome" వస్తుంది — రక్తంలో oxygen తక్కువవుతుంది. ఇవి ఎక్కువగా పొలాల నుండి వస్తాయి.',
    },
    'Lead': {
        'unit': 'mg/L', 'safe_min': 0, 'safe_max': 0.01, 'icon': '☠️',
        'desc': 'Lead contamination level',
        'te_name': 'Lead (సీసం)',
        'te_safe': 'సురక్షిత విలువ: 0.01 mg/L కంటే తక్కువ',
        'te_danger': '🚨 అత్యంత ప్రమాదకరం! ఏ మాత్రం ఎక్కువైనా brain damage, kidney failure వస్తాయి. పిల్లల తెలివి తగ్గుతుంది. పాత పైపుల నుండి వస్తుంది.',
    },
    'Arsenic': {
        'unit': 'mg/L', 'safe_min': 0, 'safe_max': 0.01, 'icon': '💀',
        'desc': 'Arsenic contamination',
        'te_name': 'Arsenic (ఆర్సెనిక్)',
        'te_safe': 'సురక్షిత విలువ: 0.01 mg/L కంటే తక్కువ',
        'te_danger': '🚨 అత్యంత ప్రమాదకరం! దీర్ఘకాలం తాగితే skin cancer, lung cancer వస్తాయి. చర్మంపై మచ్చలు, చేతులు కాళ్ళు తిమ్మిరి అవుతాయి. భూగర్భ జలాల్లో సహజంగా ఉంటుంది.',
    },
    'Fluoride': {
        'unit': 'mg/L', 'safe_min': 0, 'safe_max': 1.5, 'icon': '🦷',
        'desc': 'Fluoride concentration',
        'te_name': 'Fluoride (ఫ్లోరైడ్)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 1.5 mg/L',
        'te_danger': 'తక్కువైతే పళ్ళు పాడవుతాయి. కానీ ఎక్కువైతే Fluorosis వస్తుంది — పళ్ళపై పచ్చ/గోధుమ మచ్చలు, ఎముకలు వంకరగా అవుతాయి. Telangana లో చాలా villages లో ఈ సమస్య ఉంది!',
    },
    'Chloride': {
        'unit': 'mg/L', 'safe_min': 0, 'safe_max': 250, 'icon': '🧂',
        'desc': 'Chloride ion content',
        'te_name': 'Chloride (క్లోరైడ్)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 250 mg/L',
        'te_danger': 'ఎక్కువైతే నీళ్ళు salty (ఉప్పగా) taste అవుతాయి. Industrial pollution వల్ల వస్తుంది. Blood pressure ఉన్న వాళ్ళకు చాలా హానికరం.',
    },
    'Iron': {
        'unit': 'mg/L', 'safe_min': 0, 'safe_max': 0.3, 'icon': '🔩',
        'desc': 'Iron concentration',
        'te_name': 'Iron (ఇనుము)',
        'te_safe': 'సురక్షిత విలువ: 0 నుండి 0.3 mg/L',
        'te_danger': 'ఎక్కువైతే నీళ్ళు పసుపు/తుప్పు రంగులో కనిపిస్తాయి, మెటాలిక్ taste వస్తుంది. Liver మరియు stomach కి హాని కలిగిస్తుంది. పాత iron పైపుల వల్ల వస్తుంది.',
    },
}

@app.route('/')
def index():
    return render_template('index.html',
                           features=FEATURES,
                           stats=STATS,
                           feature_info=FEATURE_INFO,
                           accuracy=round(MODEL_ACCURACY * 100, 2))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        values = [float(data[f]) for f in FEATURES]
        arr = np.array(values).reshape(1, -1)
        arr_scaled = scaler.transform(arr)
        prediction = model.predict(arr_scaled)[0]
        proba = model.predict_proba(arr_scaled)[0]
        confidence = float(max(proba)) * 100

        # Parameter analysis
        warnings = []
        for f in FEATURES:
            val = float(data[f])
            info = FEATURE_INFO[f]
            if val < info['safe_min'] or val > info['safe_max']:
                warnings.append({
                    'param': f,
                    'value': val,
                    'unit': info['unit'],
                    'safe_range': f"{info['safe_min']} - {info['safe_max']} {info['unit']}",
                    'status': 'high' if val > info['safe_max'] else 'low'
                })

        # Sort feature importance for this prediction
        imp_sorted = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]

        return jsonify({
            'prediction': int(prediction),
            'potable': bool(prediction == 1),
            'confidence': round(confidence, 1),
            'safe_probability': round(float(proba[1]) * 100, 1),
            'unsafe_probability': round(float(proba[0]) * 100, 1),
            'warnings': warnings,
            'top_features': imp_sorted,
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/stats')
def api_stats():
    return jsonify({
        'accuracy': MODEL_ACCURACY,
        'features': FEATURES,
        'feature_importance': feature_importance,
        'stats': STATS
    })

# ── Village Safety Checker ────────────────────────────────────────────────────
@app.route('/village')
def village():
    return render_template('village.html',
                           features=FEATURES,
                           feature_info=FEATURE_INFO,
                           stats=STATS)

@app.route('/village/check', methods=['POST'])
def village_check():
    try:
        data = request.get_json()
        values = [float(data[f]) for f in FEATURES]
        arr = np.array(values).reshape(1, -1)
        arr_scaled = scaler.transform(arr)
        prediction = model.predict(arr_scaled)[0]
        proba = model.predict_proba(arr_scaled)[0]
        safe_prob = float(proba[1])

        param_scores = []
        total_score  = 0.0
        failed, caution_list = [], []

        for f in FEATURES:
            val  = float(data[f])
            info = FEATURE_INFO[f]
            smin, smax = info['safe_min'], info['safe_max']

            if smin == 0:
                if val <= smax:                        pts, status = 100, 'safe'
                elif val <= smax * 1.5:                pts, status = 50,  'caution'
                else:                                  pts, status = 0,   'danger'
            else:
                if smin <= val <= smax:                pts, status = 100, 'safe'
                elif (smin*0.85<=val<smin) or (smax<val<=smax*1.15): pts, status = 50, 'caution'
                else:                                  pts, status = 0,   'danger'

            total_score += pts / len(FEATURES)
            param_scores.append({'param':f,'value':round(val,4),'unit':info['unit'],
                'safe_min':smin,'safe_max':smax,'status':status,'pts':pts,'icon':info['icon']})
            if status == 'danger':   failed.append(f)
            elif status == 'caution': caution_list.append(f)

        blended = round((total_score * 0.6) + (safe_prob * 100 * 0.4), 1)
        blended = max(0, min(100, blended))

        if blended >= 70:
            zone,zone_te,zone_en = 'safe','సురక్షితం — తాగవచ్చు ✅','SAFE — Drinkable'
            advice_te = 'ఈ నీళ్ళు తాగడానికి సురక్షితంగా ఉన్నాయి.'
            advice_en = 'This water is safe for drinking.'
        elif blended >= 40:
            zone,zone_te,zone_en = 'caution','జాగ్రత్త — Filter చేయండి ⚠️','CAUTION — Needs Treatment'
            advice_te = 'నేరుగా తాగకండి. Boil లేదా Filter చేసి తాగండి.'
            advice_en = 'Do not drink directly. Boil or filter before use.'
        else:
            zone,zone_te,zone_en = 'danger','ప్రమాదం — తాగకూడదు ❌','DANGER — Not Safe'
            advice_te = 'ఈ నీళ్ళు తాగడం చాలా ప్రమాదకరం! వేరే నీళ్ళు వాడండి.'
            advice_en = 'Extremely dangerous! Use an alternative water source immediately.'

        return jsonify({'score':blended,'zone':zone,'zone_te':zone_te,'zone_en':zone_en,
            'advice_te':advice_te,'advice_en':advice_en,'potable':bool(prediction==1),
            'safe_prob':round(safe_prob*100,1),'param_scores':param_scores,
            'failed':failed,'caution':caution_list,'status':'ok'})
    except Exception as e:
        return jsonify({'status':'error','message':str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
