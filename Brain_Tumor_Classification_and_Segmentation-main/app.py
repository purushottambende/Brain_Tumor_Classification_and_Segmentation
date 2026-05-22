from flask import Flask, render_template, request, flash, redirect, url_for
from werkzeug.utils import secure_filename
import os
from models.predict import classify_tumor, segment_tumor

app = Flask(__name__)

# Configuration
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Use relative paths based on application root
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            # Get patient information
            name = request.form.get('name')
            age = request.form.get('age')
            gender = request.form.get('gender')

            # Validate file upload
            if 'mri_image' not in request.files:
                flash('No file uploaded', 'error')
                return render_template('index.html', tumor=None)

            file = request.files['mri_image']
            if file.filename == '':
                flash('No file selected', 'error')
                return render_template('index.html', tumor=None)

            if not allowed_file(file.filename):
                flash('Invalid file type. Please upload PNG, JPG, or JPEG', 'error')
                return render_template('index.html', tumor=None)

            # Save uploaded file
            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(save_path)

            print(f"✅ Saved original image at: {save_path}")
            print(f"✅ File exists after save? {os.path.exists(save_path)}")

            # Run predictions
            tumor_type = classify_tumor(save_path)
            segmented_path = segment_tumor(save_path)
            
            print(f"✅ Saved segmented image at: {segmented_path}")
            print(f"✅ Segmentation file exists? {os.path.exists(segmented_path)}")

            # Convert to web-safe URLs
            original_image_url = f"/static/uploads/{filename}"
            segmented_filename = f"segmented_{filename}"
            segmented_image_url = f"/static/uploads/{segmented_filename}"

            return render_template('index.html',
                                   tumor=tumor_type,
                                   original_image=original_image_url,
                                   image_path=segmented_image_url,
                                   patient_name=name,
                                   patient_age=age,
                                   patient_gender=gender)
        
        except Exception as e:
            print(f"❌ Error processing request: {e}")
            flash(f'Error processing image: {str(e)}', 'error')
            return render_template('index.html', tumor=None)

    return render_template('index.html', tumor=None)

if __name__ == '__main__':
    # Get configuration from environment or use defaults
    debug_mode = os.environ.get('FLASK_DEBUG', 'True') == 'True'
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', 5000))
    
    print("\n" + "="*50)
    print("🧠 Brain Tumor Classification & Segmentation")
    print("="*50)
    print(f"Server running on: http://{host}:{port}")
    print(f"Debug mode: {debug_mode}")
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print("Press CTRL+C to quit")
    print("="*50 + "\n")
    
    app.run(host=host, port=port, debug=debug_mode)
