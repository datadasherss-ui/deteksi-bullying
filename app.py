import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

# =========================
# LOAD MODEL (PIPELINE - FIXED)
# =========================
def load_model():
    try:
        # HANYA load model pipeline (TF-IDF sudah termasuk di dalamnya)
        model = joblib.load('cyberbullying_model.pkl')
        print("✅ Model pipeline berhasil dimuat!")
        print(f"   Model type: {type(model).__name__}")
        
        # Verifikasi bahwa ini adalah pipeline dengan TF-IDF
        if hasattr(model, 'named_steps'):
            steps = list(model.named_steps.keys())
            print(f"   Pipeline steps: {steps}")
            if 'tfidf' in steps:
                print("   ✓ TF-IDF sudah termasuk dalam pipeline")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None


# Load model saat aplikasi dijalankan
model = load_model()

# =========================
# ROUTES (TIDAK PERLU DIUBAH)
# =========================
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        text = request.form.get('text', '')

        if not text.strip():
            return render_template(
                'index.html',
                error="Masukkan teks terlebih dahulu!"
            )

        # Preprocessing sederhana (harus sama seperti training)
        def clean_text(text):
            import re
            text = str(text).lower()
            text = re.sub(r'@\w+', '', text)
            text = re.sub(r'http\S+|www\S+|https\S+', '', text)
            text = re.sub(r'[^a-z\s]', '', text)
            text = re.sub(r'\s+', ' ', text).strip()
            return text
        
        cleaned_text = clean_text(text)

        # Prediksi langsung dengan pipeline (TIDAK PERLU vectorizer.transform terpisah!)
        # Pipeline akan otomatis melakukan: cleaning → TF-IDF → prediction
        prediction = model.predict([cleaned_text])[0]
        prediction_proba = model.predict_proba([cleaned_text])[0]

        label = "Bullying" if prediction == 1 else "Tidak Bullying"
        confidence = round(float(prediction_proba[prediction]) * 100, 2)
        color = "danger" if prediction == 1 else "success"

        # Penjelasan & saran
        if prediction == 1:
            explanation = (
                "Teks mengandung indikasi bullying berdasarkan pola "
                "yang dipelajari oleh model machine learning."
            )
            suggestions = [
                "Hindari penggunaan kata-kata kasar atau menghina",
                "Gunakan bahasa yang lebih sopan dan konstruktif",
                "Pertimbangkan dampak kata-kata terhadap orang lain"
            ]
        else:
            explanation = (
                "Teks tidak mengandung indikasi bullying "
                "berdasarkan analisis model."
            )
            suggestions = [
                "Pertahankan komunikasi yang sehat",
                "Tetap perhatikan pilihan kata",
                "Hindari kata-kata yang berpotensi disalahartikan"
            ]

        return render_template(
            'result.html',
            text=text,
            prediction=label,
            confidence=confidence,
            color=color,
            explanation=explanation,
            suggestions=suggestions
        )

    except Exception as e:
        return render_template(
            'index.html',
            error=f"Terjadi error: {str(e)}"
        )


# =========================
# API ENDPOINT (DIPERBAIKI)
# =========================
@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        text = data.get('text', '')

        if not text.strip():
            return jsonify({'error': 'Text is required'}), 400

        # Preprocessing
        def clean_text(text):
            import re
            text = str(text).lower()
            text = re.sub(r'@\w+', '', text)
            text = re.sub(r'http\S+|www\S+|https\S+', '', text)
            text = re.sub(r'[^a-z\s]', '', text)
            text = re.sub(r'\s+', ' ', text).strip()
            return text
        
        cleaned_text = clean_text(text)

        # Predict dengan pipeline
        prediction = model.predict([cleaned_text])[0]
        prediction_proba = model.predict_proba([cleaned_text])[0]

        return jsonify({
            'text': text,
            'cleaned_text': cleaned_text,
            'prediction': 'Bullying' if prediction == 1 else 'Not Bullying',
            'prediction_label': int(prediction),
            'confidence': float(prediction_proba[prediction]),
            'probabilities': {
                'not_bullying': float(prediction_proba[0]),
                'bullying': float(prediction_proba[1])
            },
            'model_type': 'Pipeline (TF-IDF + SVC)',
            'note': 'TF-IDF already fitted inside pipeline'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# =========================
# HEALTH CHECK (DIPERBAIKI)
# =========================
@app.route('/health')
def health_check():
    if model is not None:
        # Cek apakah model adalah pipeline
        is_pipeline = hasattr(model, 'named_steps')
        has_tfidf = False
        if is_pipeline:
            has_tfidf = 'tfidf' in model.named_steps
        
        return jsonify({
            'status': 'healthy',
            'model_loaded': True,
            'model_type': type(model).__name__,
            'is_pipeline': is_pipeline,
            'has_tfidf_in_pipeline': has_tfidf,
            'pipeline_steps': list(model.named_steps.keys()) if is_pipeline else []
        })
    return jsonify({'status': 'unhealthy', 'model_loaded': False}), 500


# =========================
# RUN APP (TIDAK PERLU DIUBAH)
# =========================
import os

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port)
