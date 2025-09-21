import sys
import os
from flask import Flask, request, jsonify
from PIL import Image
import io
import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
import torchvision.models as models
import torch.nn as nn

app = Flask(__name__)


# 定义与训练时匹配的模型结构
class BreedModel(nn.Module):
    def __init__(self, num_classes):
        super(BreedModel, self).__init__()
        # 使用ResNet50作为backbone
        self.backbone = models.resnet50(weights='IMAGENET1K_V1')

        # 替换最后的全连接层为 Sequential（与训练时一致）
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


# 全局变量
model = None
class_names = []
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model():
    """加载品种分类模型"""
    global model, class_names

    try:
        # 读取类别名称
        with open('data/oxford_pets/class_names.txt', 'r', encoding='utf-8') as f:
            class_names = [line.strip() for line in f.readlines() if line.strip()]

        print(f"读取到{len(class_names)}个品种类别")

        # 创建模型（使用与训练时相同的结构）
        model = BreedModel(len(class_names)).to(device)

        # 加载权重
        checkpoint = torch.load('models/breed_model.pth', map_location=device, weights_only=False)

        # 打印模型键名以便调试
        print("模型权重键:")
        for key in list(checkpoint['model_state_dict'].keys())[:5]:
            print(f"  {key}")
        print("  ...")

        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        print(f"模型加载成功！")
        print(f"使用设备: {device}")
        return True

    except Exception as e:
        print(f"模型加载失败: {e}")
        return False


def predict_image(image):
    """预测图像品种"""
    if model is None:
        return None

    # 图像预处理（与训练时保持一致）
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)

        # 获取top-3预测
        top_probs, top_indices = torch.topk(probabilities, 3)

        results = []
        for i in range(3):
            breed_name = class_names[top_indices[0][i].item()]
            confidence = top_probs[0][i].item()

            # 美化品种名称
            formatted_name = breed_name.replace('_', ' ').title()
            if 'Shiba Inu' in formatted_name:
                formatted_name = 'Shiba Inu'
            elif 'Saint Bernard' in formatted_name:
                formatted_name = 'Saint Bernard'

            results.append({
                'breed': formatted_name,
                'confidence': f"{confidence * 100:.1f}%",
                'raw_confidence': confidence
            })

    return results


@app.route('/')
def index():
    """测试页面"""
    return '''
    <!DOCTYPE html>
    <html lang="zh">
    <head>
        <meta charset="UTF-8">
        <title>AI宠物品种识别专家系统</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }

            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }

            .container {
                max-width: 1000px;
                margin: 0 auto;
                background: rgba(255, 255, 255, 0.95);
                border-radius: 20px;
                padding: 40px;
                box-shadow: 0 20px 40px rgba(0,0,0,0.15);
                backdrop-filter: blur(10px);
            }

            .header {
                text-align: center;
                margin-bottom: 40px;
            }

            .header h1 {
                color: #2c3e50;
                font-size: 2.5em;
                margin-bottom: 10px;
                background: linear-gradient(45deg, #667eea, #764ba2);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }

            .stats-card {
                background: linear-gradient(45deg, #f8f9fa, #e9ecef);
                padding: 20px;
                border-radius: 15px;
                margin: 25px 0;
                border-left: 5px solid #007bff;
                box-shadow: 0 5px 15px rgba(0,0,0,0.08);
            }

            .upload-area { 
                border: 3px dashed #007bff; 
                padding: 60px 40px; 
                text-align: center; 
                margin: 30px 0; 
                border-radius: 20px;
                background: linear-gradient(45deg, #f8f9fa, #e3f2fd);
                transition: all 0.3s ease;
                position: relative;
                overflow: hidden;
            }

            .upload-area::before {
                content: '';
                position: absolute;
                top: -50%;
                left: -50%;
                width: 200%;
                height: 200%;
                background: linear-gradient(45deg, transparent, rgba(0,123,255,0.1), transparent);
                transform: rotate(45deg);
                transition: all 0.6s ease;
                opacity: 0;
            }

            .upload-area:hover::before {
                opacity: 1;
                animation: shimmer 2s infinite;
            }

            @keyframes shimmer {
                0% { transform: translateX(-100%) translateY(-100%) rotate(45deg); }
                100% { transform: translateX(100%) translateY(100%) rotate(45deg); }
            }

            .upload-area:hover {
                background: linear-gradient(45deg, #e3f2fd, #bbdefb);
                transform: translateY(-5px);
                box-shadow: 0 10px 25px rgba(0,123,255,0.2);
            }

            .file-input {
                margin: 20px 0;
                position: relative;
                display: inline-block;
            }

            .upload-btn {
                background: linear-gradient(45deg, #007bff, #0056b3);
                color: white;
                border: none;
                padding: 15px 35px;
                border-radius: 30px;
                cursor: pointer;
                font-size: 18px;
                font-weight: 600;
                transition: all 0.3s ease;
                box-shadow: 0 8px 20px rgba(0,123,255,0.3);
                position: relative;
                overflow: hidden;
            }

            .upload-btn::before {
                content: '';
                position: absolute;
                top: 0;
                left: -100%;
                width: 100%;
                height: 100%;
                background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
                transition: all 0.5s ease;
            }

            .upload-btn:hover::before {
                left: 100%;
            }

            .upload-btn:hover {
                transform: translateY(-3px);
                box-shadow: 0 12px 30px rgba(0,123,255,0.4);
            }

            .result { 
                background: linear-gradient(45deg, #e8f5e8, #c8e6c9); 
                padding: 30px; 
                margin: 30px 0; 
                border-radius: 15px; 
                border-left: 6px solid #28a745;
                box-shadow: 0 8px 25px rgba(40,167,69,0.2);
                animation: slideIn 0.5s ease;
            }

            @keyframes slideIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }

            .prediction { 
                background: linear-gradient(45deg, white, #f8f9ff); 
                margin: 20px 0; 
                padding: 25px; 
                border-radius: 12px; 
                display: flex;
                justify-content: space-between;
                align-items: center;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
                transition: all 0.3s ease;
                position: relative;
                overflow: hidden;
            }

            .prediction::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                width: 4px;
                height: 100%;
                transition: width 0.3s ease;
            }

            .prediction:nth-child(1)::before { background: #007bff; }
            .prediction:nth-child(2)::before { background: #28a745; }
            .prediction:nth-child(3)::before { background: #ffc107; }

            .prediction:hover {
                transform: translateX(10px);
                box-shadow: 0 8px 25px rgba(0,0,0,0.15);
            }

            .prediction:hover::before {
                width: 8px;
            }

            .breed-info {
                display: flex;
                flex-direction: column;
            }

            .breed-name {
                font-size: 22px;
                font-weight: 700;
                color: #2c3e50;
                margin-bottom: 5px;
            }

            .breed-rank {
                color: #6c757d;
                font-size: 14px;
            }

            .confidence {
                font-size: 24px;
                font-weight: 800;
                text-align: right;
            }

            .confidence.high { color: #007bff; }
            .confidence.medium { color: #28a745; }
            .confidence.low { color: #ffc107; }

            .loading { 
                color: #007bff; 
                text-align: center;
                padding: 40px;
                font-size: 20px;
                animation: pulse 1.5s infinite;
            }

            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.5; }
            }

            .error {
                background: linear-gradient(45deg, #f8d7da, #f1aeb5);
                color: #721c24;
                border-left: 6px solid #dc3545;
            }

            .confidence-indicator {
                text-align: center;
                margin-top: 20px;
                padding: 15px;
                border-radius: 10px;
                font-weight: 600;
            }

            .confidence-high {
                background: linear-gradient(45deg, #d4edda, #c3e6cb);
                color: #155724;
            }

            .confidence-medium {
                background: linear-gradient(45deg, #fff3cd, #ffeaa7);
                color: #856404;
            }

            .confidence-low {
                background: linear-gradient(45deg, #f8d7da, #f1aeb5);
                color: #721c24;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>AI宠物品种识别专家</h1>
                <p style="color: #6c757d; font-size: 18px;">基于深度学习的智能宠物识别系统</p>
            </div>

            <div class="stats-card">
                <div style="text-align: center;">
                    <strong style="color: #007bff; font-size: 18px;">模型性能指标</strong><br>
                    支持 37 个宠物品种 | 识别准确率 94% | Top-3 准确率 98.66%
                </div>
            </div>

            <div class="upload-area" id="uploadArea">
                <h3 style="color: #007bff; margin-bottom: 20px;">上传宠物照片进行智能识别</h3>
                <p style="color: #6c757d; margin-bottom: 20px;">支持 JPG, PNG, GIF 格式，可拖拽上传</p>
                <div class="file-input">
                    <input type="file" id="imageInput" accept="image/*" style="display: none;">
                    <button class="upload-btn" onclick="document.getElementById('imageInput').click()">
                        选择照片
                    </button>
                </div>
                <br><br>
                <button class="upload-btn" onclick="uploadImage()">开始AI识别</button>
            </div>

            <div id="result"></div>
        </div>

        <script>
        document.getElementById('imageInput').addEventListener('change', function(e) {
            if (e.target.files.length > 0) {
                const fileName = e.target.files[0].name;
                document.querySelector('.upload-area h3').innerHTML = 
                    `已选择: ${fileName}<br>点击"开始AI识别"进行分析`;
            }
        });

        async function uploadImage() {
            const input = document.getElementById('imageInput');
            const resultDiv = document.getElementById('result');

            if (!input.files[0]) {
                alert('请先选择一张宠物照片');
                return;
            }

            resultDiv.innerHTML = '<div class="result loading">AI正在深度分析图像特征，请稍候...</div>';

            const formData = new FormData();
            formData.append('file', input.files[0]);

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();

                if (result.success) {
                    let html = '<div class="result"><h3 style="margin-bottom: 25px;">识别结果 (Top-3 预测):</h3>';

                    result.predictions.forEach((pred, index) => {
                        const medals = ['🥇 第一候选', '🥈 第二候选', '🥉 第三候选'];
                        const confidenceClass = pred.raw_confidence > 0.8 ? 'high' : 
                                              pred.raw_confidence > 0.6 ? 'medium' : 'low';

                        html += `<div class="prediction">
                            <div class="breed-info">
                                <div class="breed-name">${pred.breed}</div>
                                <div class="breed-rank">${medals[index]}</div>
                            </div>
                            <div class="confidence ${confidenceClass}">
                                ${pred.confidence}
                            </div>
                        </div>`;
                    });

                    // 添加置信度评估
                    const topConfidence = result.predictions[0].raw_confidence;
                    let indicator = '';
                    if (topConfidence > 0.8) {
                        indicator = '<div class="confidence-indicator confidence-high">识别置信度极高，结果非常可靠！</div>';
                    } else if (topConfidence > 0.6) {
                        indicator = '<div class="confidence-indicator confidence-medium">识别置信度良好，建议参考Top-3结果</div>';
                    } else {
                        indicator = '<div class="confidence-indicator confidence-low">识别不够确定，建议使用更清晰的照片重新识别</div>';
                    }

                    html += indicator + '</div>';
                    resultDiv.innerHTML = html;
                } else {
                    resultDiv.innerHTML = `<div class="result error">识别失败: ${result.error}</div>`;
                }
            } catch (error) {
                resultDiv.innerHTML = `<div class="result error">网络请求失败: ${error.message}</div>`;
            }
        }

        // 拖拽功能
        const uploadArea = document.getElementById('uploadArea');

        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, preventDefaults, false);
            document.body.addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        ['dragenter', 'dragover'].forEach(eventName => {
            uploadArea.addEventListener(eventName, highlight, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, unhighlight, false);
        });

        function highlight(e) {
            uploadArea.style.borderColor = '#007bff';
            uploadArea.style.backgroundColor = '#e3f2fd';
        }

        function unhighlight(e) {
            uploadArea.style.borderColor = '#007bff';
            uploadArea.style.backgroundColor = '';
        }

        uploadArea.addEventListener('drop', handleDrop, false);

        function handleDrop(e) {
            const dt = e.dataTransfer;
            const files = dt.files;

            if (files.length > 0) {
                document.getElementById('imageInput').files = files;
                const fileName = files[0].name;
                document.querySelector('.upload-area h3').innerHTML = 
                    `已选择: ${fileName}<br>点击"开始AI识别"进行分析`;
            }
        }
        </script>
    </body>
    </html>
    '''


@app.route('/predict', methods=['POST'])
def predict():
    """预测API"""
    if model is None:
        return jsonify({'success': False, 'error': '模型未加载'})

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': '没有上传文件'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': '没有选择文件'})

    try:
        # 读取并预测图像
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        predictions = predict_image(image)

        if predictions:
            return jsonify({'success': True, 'predictions': predictions})
        else:
            return jsonify({'success': False, 'error': '预测过程出现错误'})

    except Exception as e:
        return jsonify({'success': False, 'error': f'图像处理失败: {str(e)}'})


@app.route('/health')
def health_check():
    """健康检查API"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'device': str(device),
        'supported_breeds': len(class_names) if class_names else 0
    })


if __name__ == '__main__':
    print("=== AI宠物品种识别专家系统 ===")
    print("正在启动...")

    # 检查必需文件
    if not os.path.exists('models/breed_model.pth'):
        print("❌ 错误: 找不到模型文件 models/breed_model.pth")
        exit(1)

    if not os.path.exists('data/oxford_pets/class_names.txt'):
        print("❌ 错误: 找不到类别文件 data/oxford_pets/class_names.txt")
        exit(1)

    print("📁 文件检查通过")

    # 加载模型
    if load_model():
        print("✅ 模型加载成功!")
        print(f"🎯 支持品种数量: {len(class_names)}")
        print(f"💻 计算设备: {device}")
        print("🌐 启动Web服务器...")
        print("📱 请访问: http://localhost:5000")
        print("=" * 50)
        app.run(debug=True, port=5000, host='0.0.0.0')
    else:
        print("❌ 模型加载失败，程序退出")
        exit(1)
