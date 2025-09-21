from flask import Flask, request, render_template, jsonify, redirect, url_for
import os
from werkzeug.utils import secure_filename
import torch
from PIL import Image
import io
import base64

# 导入现有的预测模块
from src.predict import PetPredictor
from src.breed.breed_predict import BreedPredictor

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# 确保上传文件夹存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 初始化预测器
try:
    # 猫狗二分类预测器
    binary_predictor = PetPredictor('models/pet_model.pth')
    print("猫狗分类模型加载成功")
except Exception as e:
    print(f"猫狗分类模型加载失败: {e}")
    binary_predictor = None

try:
    # 品种分类预测器
    breed_predictor = BreedPredictor(
        'models/breed_model.pth',
        'data/oxford_pets/class_names.txt'
    )
    print("品种分类模型加载成功")
except Exception as e:
    print(f"品种分类模型加载失败: {e}")
    breed_predictor = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'gif'}


@app.route('/')
def index():
    """主页，提供两种分类模式选择"""
    return render_template('index.html')


@app.route('/binary')
def binary_classify():
    """猫狗二分类页面"""
    return render_template('binary_classify.html')


@app.route('/breed')
def breed_classify():
    """品种分类页面"""
    return render_template('breed_classify.html')


@app.route('/predict/binary', methods=['POST'])
def predict_binary():
    """猫狗二分类预测"""
    if 'file' not in request.files:
        return jsonify({'error': '没有上传文件'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '没有选择文件'})

    if not binary_predictor:
        return jsonify({'error': '猫狗分类模型未加载'})

    if file and allowed_file(file.filename):
        try:
            # 直接从内存读取图像
            image = Image.open(io.BytesIO(file.read())).convert('RGB')

            # 预测
            result = binary_predictor.predict(image)

            # 转换图像为base64以在前端显示
            img_buffer = io.BytesIO()
            image.save(img_buffer, format='JPEG')
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()

            return jsonify({
                'success': True,
                'prediction': result['class'],
                'confidence': result['confidence'],
                'image': f"data:image/jpeg;base64,{img_base64}"
            })

        except Exception as e:
            return jsonify({'error': f'预测失败: {str(e)}'})

    return jsonify({'error': '文件格式不支持'})


@app.route('/predict/breed', methods=['POST'])
def predict_breed():
    """品种分类预测"""
    if 'file' not in request.files:
        return jsonify({'error': '没有上传文件'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '没有选择文件'})

    if not breed_predictor:
        return jsonify({'error': '品种分类模型未加载'})

    if file and allowed_file(file.filename):
        try:
            # 直接从内存读取图像
            image = Image.open(io.BytesIO(file.read())).convert('RGB')

            # 预测Top-3结果
            results = breed_predictor.predict(image, top_k=3)

            # 添加品种信息
            for result in results:
                breed_info = breed_predictor.get_breed_info(result['breed'])
                result.update(breed_info)

            # 转换图像为base64
            img_buffer = io.BytesIO()
            image.save(img_buffer, format='JPEG')
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()

            return jsonify({
                'success': True,
                'predictions': results,
                'image': f"data:image/jpeg;base64,{img_base64}"
            })

        except Exception as e:
            return jsonify({'error': f'预测失败: {str(e)}'})

    return jsonify({'error': '文件格式不支持'})


@app.route('/api/models/status')
def models_status():
    """检查模型加载状态"""
    return jsonify({
        'binary_model': binary_predictor is not None,
        'breed_model': breed_predictor is not None,
        'supported_breeds': len(breed_predictor.class_names) if breed_predictor else 0
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
