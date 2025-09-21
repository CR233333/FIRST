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
import numpy as np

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

        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        print(f"模型加载成功！")
        print(f"使用设备: {device}")

        # 测试模型输出
        test_input = torch.randn(1, 3, 224, 224).to(device)
        with torch.no_grad():
            test_output = model(test_input)
            test_probs = F.softmax(test_output, dim=1)
            print(f"测试输出形状: {test_output.shape}")
            print(f"测试概率范围: {test_probs.min().item():.6f} - {test_probs.max().item():.6f}")

        return True

    except Exception as e:
        print(f"模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def predict_image(image):
    """预测图像品种 - 增强版本"""
    if model is None:
        return None

    try:
        # 确保图像是RGB格式
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # 图像预处理 - 完全匹配训练时的处理
        transform = transforms.Compose([
            transforms.Resize((224, 224)),  # 直接调整到224x224
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        input_tensor = transform(image).unsqueeze(0).to(device)

        # 确保模型在评估模式
        model.eval()

        with torch.no_grad():
            # 前向传播
            outputs = model(input_tensor)

            # 调试信息
            print(f"模型原始输出统计:")
            print(f"  形状: {outputs.shape}")
            print(f"  范围: [{outputs.min().item():.4f}, {outputs.max().item():.4f}]")
            print(f"  均值: {outputs.mean().item():.4f}")
            print(f"  标准差: {outputs.std().item():.4f}")

            # 应用 softmax
            probabilities = F.softmax(outputs, dim=1)

            print(f"Softmax后概率统计:")
            print(f"  最大概率: {probabilities.max().item():.6f}")
            print(f"  概率和: {probabilities.sum().item():.6f}")

            # 检查是否存在异常
            if torch.isnan(probabilities).any():
                print("警告: 检测到NaN值")
                return None

            if torch.isinf(probabilities).any():
                print("警告: 检测到无穷大值")
                return None

            # 获取top-5预测以便更好地分析
            top_probs, top_indices = torch.topk(probabilities, min(5, len(class_names)))

            print(f"Top-5 预测:")
            for i in range(min(5, len(class_names))):
                breed_name = class_names[top_indices[0][i].item()]
                confidence = top_probs[0][i].item()
                print(f"  {i + 1}. {breed_name}: {confidence:.6f} ({confidence * 100:.2f}%)")

            # 返回top-3结果
            results = []
            for i in range(min(3, len(class_names))):
                breed_name = class_names[top_indices[0][i].item()]
                confidence = top_probs[0][i].item()

                # 美化品种名称
                formatted_name = breed_name.replace('_', ' ').title()

                results.append({
                    'breed': formatted_name,
                    'confidence': f"{confidence * 100:.1f}%",
                    'raw_confidence': confidence
                })

            return results

    except Exception as e:
        print(f"预测过程出错: {e}")
        import traceback
        traceback.print_exc()
        return None


# 添加图像预处理检查函数
def check_image_preprocessing(image):
    """检查图像预处理是否正确"""
    print(f"原始图像信息:")
    print(f"  尺寸: {image.size}")
    print(f"  模式: {image.mode}")

    # 转换为tensor进行检查
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    tensor_img = transform(image)
    print(f"预处理后tensor信息:")
    print(f"  形状: {tensor_img.shape}")
    print(f"  数值范围: [{tensor_img.min():.4f}, {tensor_img.max():.4f}]")
    print(f"  均值: {tensor_img.mean():.4f}")

    # 应用归一化
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    normalized_tensor = normalize(tensor_img)
    print(f"归一化后tensor信息:")
    print(f"  数值范围: [{normalized_tensor.min():.4f}, {normalized_tensor.max():.4f}]")
    print(f"  均值: {normalized_tensor.mean():.4f}")


@app.route('/')
def index():
    """测试页面 - 添加调试信息显示"""
    return '''
    <!DOCTYPE html>
    <html lang="zh">
    <head>
        <meta charset="UTF-8">
        <title>AI宠物品种识别 - 调试版本</title>
        <style>
            body { 
                font-family: Arial, sans-serif; 
                max-width: 1000px; 
                margin: 0 auto; 
                padding: 20px; 
                background: #f5f5f5;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            .upload-area { 
                border: 3px dashed #007bff; 
                padding: 40px; 
                text-align: center; 
                margin: 20px 0; 
                border-radius: 10px;
                background: #f8f9fa;
            }
            .result { 
                background: #e8f5e8; 
                padding: 20px; 
                margin: 20px 0; 
                border-radius: 8px; 
                border-left: 4px solid #28a745;
            }
            .debug-info {
                background: #fff3cd;
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
                font-family: monospace;
                font-size: 12px;
                border-left: 4px solid #ffc107;
            }
            .prediction { 
                background: white; 
                margin: 10px 0; 
                padding: 15px; 
                border-radius: 5px; 
                display: flex;
                justify-content: space-between;
                align-items: center;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            }
            .loading { 
                color: #007bff; 
                text-align: center;
                padding: 20px;
            }
            .error {
                background: #f8d7da;
                color: #721c24;
                border-left: 4px solid #dc3545;
            }
            button {
                background: #007bff;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 5px;
                cursor: pointer;
                margin: 5px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1 style="text-align: center;">AI宠物品种识别 - 调试版本</h1>

            <div class="upload-area">
                <h3>选择宠物照片</h3>
                <input type="file" id="imageInput" accept="image/*" style="margin: 10px;">
                <br><br>
                <button onclick="uploadImage()">开始识别</button>
                <button onclick="checkHealth()">检查系统状态</button>
            </div>

            <div id="result"></div>
        </div>

        <script>
        async function uploadImage() {
            const input = document.getElementById('imageInput');
            const resultDiv = document.getElementById('result');

            if (!input.files[0]) {
                alert('请选择一张宠物照片');
                return;
            }

            resultDiv.innerHTML = '<div class="result loading">正在分析...</div>';

            const formData = new FormData();
            formData.append('file', input.files[0]);

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();

                if (result.success) {
                    let html = '<div class="result"><h3>识别结果:</h3>';

                    if (result.debug_info) {
                        html += '<div class="debug-info"><strong>调试信息:</strong><br>' + 
                               result.debug_info.replace(/\\n/g, '<br>') + '</div>';
                    }

                    result.predictions.forEach((pred, index) => {
                        const medal = index === 0 ? '🥇' : index === 1 ? '🥈' : '🥉';
                        html += `<div class="prediction">
                            <div>
                                <strong>${medal} ${pred.breed}</strong>
                                <br><small>置信度: ${pred.raw_confidence}</small>
                            </div>
                            <div style="font-size: 18px; font-weight: bold;">
                                ${pred.confidence}
                            </div>
                        </div>`;
                    });
                    html += '</div>';
                    resultDiv.innerHTML = html;
                } else {
                    resultDiv.innerHTML = `<div class="result error">识别失败: ${result.error}</div>`;
                }
            } catch (error) {
                resultDiv.innerHTML = `<div class="result error">请求失败: ${error.message}</div>`;
            }
        }

        async function checkHealth() {
            try {
                const response = await fetch('/health');
                const result = await response.json();

                let html = '<div class="result"><h3>系统状态:</h3>';
                html += `<p>状态: ${result.status}</p>`;
                html += `<p>模型已加载: ${result.model_loaded}</p>`;
                html += `<p>计算设备: ${result.device}</p>`;
                html += `<p>支持品种数: ${result.supported_breeds}</p>`;
                html += '</div>';

                document.getElementById('result').innerHTML = html;
            } catch (error) {
                document.getElementById('result').innerHTML = 
                    `<div class="result error">检查失败: ${error.message}</div>`;
            }
        }
        </script>
    </body>
    </html>
    '''


@app.route('/predict', methods=['POST'])
def predict():
    """预测API - 增加调试信息"""
    if model is None:
        return jsonify({'success': False, 'error': '模型未加载'})

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': '没有上传文件'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': '没有选择文件'})

    try:
        # 读取图像
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

        # 检查图像预处理
        check_image_preprocessing(image)

        # 预测
        predictions = predict_image(image)

        if predictions:
            return jsonify({
                'success': True,
                'predictions': predictions,
                'debug_info': f"图像尺寸: {image.size}, 模式: {image.mode}"
            })
        else:
            return jsonify({'success': False, 'error': '预测失败 - 检查控制台日志'})

    except Exception as e:
        print(f"API错误: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'处理失败: {str(e)}'})


@app.route('/health')
def health_check():
    """健康检查API"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'device': str(device),
        'supported_breeds': len(class_names) if class_names else 0,
        'class_names_sample': class_names[:5] if class_names else []
    })


if __name__ == '__main__':
    print("=== AI宠物品种识别 - 调试版本 ===")

    if load_model():
        print("启动调试Web服务器...")
        app.run(debug=True, port=5000, host='0.0.0.0')
    else:
        print("启动失败")
