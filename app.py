from flask import Flask, request, render_template
import pickle as pkl
import numpy as np

# Load the saved model and encoder
with open('knn_model.pkl', 'rb') as f:
    knn = pkl.load(f)
    
with open('knn_ohe.pkl', 'rb') as f:
    ohe = pkl.load(f)
    
app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def predict_knn():
    if request.method == 'POST':
        # 1. Capture and slice numerical features: columns 0 to 19
        x_n = [[
            float(request.form.get('age')),
            float(request.form.get('height_cm')),
            float(request.form.get('weight_kg')),
            float(request.form.get('bmi')),
            float(request.form.get('shoulder_width_cm')),
            float(request.form.get('waist_circumference_cm')),
            float(request.form.get('hip_circumference_cm')),
            float(request.form.get('waist_hip_ratio')),
            float(request.form.get('chest_circumference_cm')),
            float(request.form.get('hand_length_cm')),
            float(request.form.get('foot_length_cm')),
            float(request.form.get('neck_circumference_cm')),
            float(request.form.get('wrist_circumference_cm')),
            float(request.form.get('voice_frequency_hz')),
            float(request.form.get('stride_length_cm')),
            float(request.form.get('grip_strength_kg')),
            float(request.form.get('pulse_rate_bpm')),
            float(request.form.get('systolic_bp_mmhg')),
            float(request.form.get('body_fat_percentage')),
            float(request.form.get('bone_density_g_cm2'))
        ]]
        
        # 2. Capture and encode categorical features: columns 20 and 21
        gender = request.form.get('gender')
        age_category = request.form.get('age_category')
        
        # Apply your exact ohe transformation
        x_c = ohe.transform([[gender, age_category]])
        
        # If your ohe returns a sparse matrix, convert it to an array
        if hasattr(x_c, "toarray"):
            x_c = x_c.toarray()
            
        # 3. Stack features horizontally using NumPy
        p = np.hstack([x_n, x_c])
        
        # 4. Predict the target
        result = knn.predict(p)
        
        # Pass prediction result back to HTML template
        return render_template('index.html', prediction_text=f'Predicted Target: {result[0]}')
    
    else:
        return render_template('index.html')
    
if __name__ == "__main__":
    app.run(debug=True)
