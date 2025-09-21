# fixed_breed_classifier_chinese.py
import os
import io
from flask import Flask, request, jsonify, render_template_string
from PIL import Image
import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
import torchvision.models as models
import torch.nn as nn

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# 品种名称中英文映射表
BREED_TRANSLATION = {
    # 狗品种
    'abyssinian': '阿比西尼亚猫',
    'american_bulldog': '美国斗牛犬',
    'american_pit_bull_terrier': '美国比特犬',
    'basset_hound': '巴吉度猎犬',
    'beagle': '比格犬',
    'bengal': '孟加拉猫',
    'birman': '缅甸圣猫',
    'bombay': '孟买猫',
    'border_collie': '边境牧羊犬',
    'borzoi': '俄罗斯猎狼犬',
    'boston_terrier': '波士顿梗',
    'boxer': '拳师犬',
    'british_shorthair': '英国短毛猫',
    'chihuahua': '吉娃娃',
    'egyptian_mau': '埃及猫',
    'english_cocker_spaniel': '英国可卡犬',
    'english_setter': '英国雪达犬',
    'german_shorthaired': '德国短毛指示犬',
    'great_pyrenees': '大白熊犬',
    'havanese': '哈瓦那犬',
    'japanese_chin': '日本狆',
    'keeshond': '荷兰毛狮犬',
    'leonberger': '莱昂贝格犬',
    'maine_coon': '缅因猫',
    'miniature_pinscher': '迷你杜宾犬',
    'newfoundland': '纽芬兰犬',
    'norwegian_forest': '挪威森林猫',
    'persian': '波斯猫',
    'pomeranian': '博美犬',
    'pug': '巴哥犬',
    'ragdoll': '布偶猫',
    'russian_blue': '俄罗斯蓝猫',
    'saint_bernard': '圣伯纳犬',
    'samoyed': '萨摩耶犬',
    'scottish_fold': '苏格兰折耳猫',
    'shiba_inu': '柴犬',
    'siamese': '暹罗猫',
    'sphynx': '斯芬克斯猫',
    'staffordshire_bull_terrier': '史塔福郡斗牛梗',
    'wheaten_terrier': '软毛麦色梗',
    'yorkshire_terrier': '约克夏梗',
}


class BreedModel(nn.Module):
    """修复版本 - 匹配原始模型结构"""

    def __init__(self, num_classes):
        super(BreedModel, self).__init__()
        self.backbone = models.resnet50(weights='IMAGENET1K_V1')
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class BreedClassifier:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.class_names = []
        self.loaded = False

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def load_model(self):
        try:
            model_path = 'data/models/breed_model.pth'
            class_names_path = 'data/oxford_pets/class_names.txt'

            # 加载类别名称
            if os.path.exists(class_names_path):
                with open(class_names_path, 'r', encoding='utf-8') as f:
                    self.class_names = [line.strip() for line in f.readlines() if line.strip()]
                print(f"加载了 {len(self.class_names)} 个类别")
                print(f"类别列表: {self.class_names[:5]}...")  # 显示前5个类别
            else:
                print(f"类别文件不存在: {class_names_path}")
                return False

            # 加载模型
            if os.path.exists(model_path):
                print(f"正在加载模型: {model_path}")

                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                print(f"Checkpoint包含的键: {list(checkpoint.keys())}")

                if 'class_names' in checkpoint:
                    stored_classes = checkpoint['class_names']
                    print(f"模型中存储的类别数: {len(stored_classes)}")

                # 创建模型架构
                self.model = BreedModel(len(self.class_names)).to(self.device)

                # 加载权重
                try:
                    self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
                    print("模型权重加载成功")
                except Exception as e:
                    print(f"严格加载失败，尝试宽松加载: {e}")
                    self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)

                self.model.eval()
                self.loaded = True

                # 显示模型信息
                if 'epoch' in checkpoint:
                    print(f"训练轮次: {checkpoint['epoch']}")
                if 'best_val_acc' in checkpoint:
                    print(f"最佳验证准确率: {checkpoint['best_val_acc']:.4f}")

                print(f"模型加载成功，支持 {len(self.class_names)} 个品种")
                return True
            else:
                print(f"模型文件不存在: {model_path}")
                return False

        except Exception as e:
            print(f"模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def get_chinese_name(self, english_name):
        """将英文品种名转换为中文名"""
        # 移除下划线，转为小写
        clean_name = english_name.lower().replace('_', '_')

        # 查找映射
        if clean_name in BREED_TRANSLATION:
            return BREED_TRANSLATION[clean_name]

        # 如果没有找到精确匹配，尝试部分匹配
        for eng_key, chinese_val in BREED_TRANSLATION.items():
            if eng_key in clean_name or clean_name in eng_key:
                return chinese_val

        # 如果都没找到，返回格式化的英文名
        return english_name.replace('_', ' ').title()

    def predict(self, image):
        if not self.loaded:
            return None

        try:
            if image.mode != 'RGB':
                image = image.convert('RGB')

            input_tensor = self.transform(image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = F.softmax(outputs, dim=1)

                # 获取top-5预测
                top_probs, top_indices = torch.topk(probabilities, min(5, len(self.class_names)))

                results = []
                for i in range(len(top_probs[0])):
                    class_idx = top_indices[0][i].item()
                    confidence = top_probs[0][i].item()

                    # 获取英文名和中文名
                    english_name = self.class_names[class_idx]
                    chinese_name = self.get_chinese_name(english_name)

                    results.append({
                        'breed_chinese': chinese_name,
                        'breed_english': english_name.replace('_', ' ').title(),
                        'confidence': f"{confidence * 100:.1f}%",
                        'raw_confidence': confidence
                    })

                return results

        except Exception as e:
            print(f"预测失败: {e}")
            import traceback
            traceback.print_exc()
            return None


# 全局分类器
classifier = BreedClassifier()


@app.route('/')
def index():
    return render_template_string('''
<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <title>宠物品种智能识别系统</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Microsoft YaHei', 'Segoe UI', sans-serif; 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh; padding: 20px;
        }
        .container {
            max-width: 900px; margin: 0 auto;
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px; padding: 40px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.15);
        }
        .header { text-align: center; margin-bottom: 30px; }
        .header h1 {
            color: #2c3e50; font-size: 2.5em; margin-bottom: 10px;
            background: linear-gradient(45deg, #667eea, #764ba2);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .upload-area { 
            border: 3px dashed #007bff; padding: 50px 30px; 
            text-align: center; margin: 20px 0; border-radius: 15px;
            background: linear-gradient(45deg, #f8f9fa, #e3f2fd);
            transition: all 0.3s ease; cursor: pointer;
        }
        .upload-area.dragover {
            border-color: #28a745; 
            background: linear-gradient(45deg, #e8f5e8, #c8e6c9);
            transform: translateY(-3px);
        }
        .upload-btn {
            background: linear-gradient(45deg, #007bff, #0056b3);
            color: white; border: none; padding: 12px 30px;
            border-radius: 25px; cursor: pointer; font-size: 16px;
            margin: 8px; transition: all 0.3s ease;
        }
        .upload-btn:hover { transform: translateY(-2px); }
        .upload-btn:disabled { background: #6c757d; cursor: not-allowed; }

        .result-section { 
            background: linear-gradient(45deg, #e8f5e8, #c8e6c9); 
            padding: 25px; border-radius: 15px; margin-top: 20px;
            border-left: 5px solid #28a745;
        }
        .breed-item { 
            background: white; margin: 12px 0; padding: 20px; 
            border-radius: 15px; display: flex; 
            justify-content: space-between; align-items: center;
            transition: transform 0.2s ease;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }
        .breed-item:hover { transform: translateX(5px); }

        .breed-info {
            display: flex; flex-direction: column; gap: 5px;
        }
        .breed-chinese {
            font-size: 20px; font-weight: bold; color: #2c3e50;
        }
        .breed-english {
            font-size: 14px; color: #6c757d; font-style: italic;
        }

        .confidence { font-weight: bold; font-size: 18px; }
        .confidence.high { color: #007bff; }
        .confidence.medium { color: #28a745; }
        .confidence.low { color: #ffc107; }
        .image-preview { max-width: 200px; max-height: 200px; 
                        border-radius: 10px; margin: 15px auto; display: block; }
        .loading { color: #007bff; text-align: center; padding: 30px; 
                  font-size: 18px; animation: pulse 1.5s infinite; }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
        .status { padding: 12px; margin-bottom: 20px; border-radius: 8px; font-weight: 500; }
        .status.success { background: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
        .status.error { background: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🐾 宠物品种智能识别</h1>
            <p style="color: #6c757d; font-size: 16px;">基于ResNet50深度学习的中英文品种识别系统</p>
            <div id="modelStatus" class="status">正在检查模型状态...</div>
        </div>

        <div class="upload-area" id="uploadArea">
            <h3 id="uploadTitle" style="color: #007bff; margin-bottom: 15px;">
                📸 上传宠物照片进行品种识别
            </h3>
            <p id="uploadDesc" style="color: #6c757d; margin-bottom: 20px;">
                支持拖拽上传或点击选择 (JPG, PNG, GIF)
            </p>
            <img id="imagePreview" class="image-preview" style="display: none;">
            <div>
                <input type="file" id="imageInput" accept="image/*" style="display: none;">
                <button class="upload-btn" onclick="document.getElementById('imageInput').click()">
                    📁 选择照片
                </button>
                <button class="upload-btn" id="analyzeBtn" onclick="analyzeImage()" disabled>
                    🔍 开始识别
                </button>
            </div>
        </div>

        <div id="result"></div>
    </div>

    <script>
        let dragCounter = 0;

        // 检查模型状态
        checkModelStatus();

        async function checkModelStatus() {
            try {
                const response = await fetch('/health');
                const status = await response.json();
                const statusDiv = document.getElementById('modelStatus');

                if (status.model_loaded) {
                    statusDiv.textContent = `✅ 模型已就绪 - 支持 ${status.supported_breeds} 个品种的中英文识别`;
                    statusDiv.className = 'status success';
                } else {
                    statusDiv.textContent = '❌ 模型加载失败，请检查文件';
                    statusDiv.className = 'status error';
                }
            } catch (error) {
                console.error('状态检查失败:', error);
                document.getElementById('modelStatus').textContent = '❌ 无法连接到服务器';
                document.getElementById('modelStatus').className = 'status error';
            }
        }

        document.getElementById('imageInput').addEventListener('change', function(e) {
            if (e.target.files.length > 0) {
                previewImage(e.target.files[0]);
            }
        });

        function previewImage(file) {
            if (!file.type.startsWith('image/')) {
                alert('请选择图片文件');
                return;
            }

            const reader = new FileReader();
            reader.onload = function(e) {
                const preview = document.getElementById('imagePreview');
                preview.src = e.target.result;
                preview.style.display = 'block';

                document.getElementById('uploadTitle').textContent = '📸 已选择: ' + file.name;
                document.getElementById('uploadDesc').textContent = '点击"开始识别"进行中英文品种分析';
                document.getElementById('analyzeBtn').disabled = false;
            };
            reader.readAsDataURL(file);
        }

        // 拖拽功能
        const uploadArea = document.getElementById('uploadArea');

        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        uploadArea.addEventListener('dragenter', function(e) {
            dragCounter++;
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', function(e) {
            dragCounter--;
            if (dragCounter <= 0) {
                uploadArea.classList.remove('dragover');
                dragCounter = 0;
            }
        });

        uploadArea.addEventListener('drop', function(e) {
            dragCounter = 0;
            uploadArea.classList.remove('dragover');

            const files = e.dataTransfer.files;
            if (files.length > 0 && files[0].type.startsWith('image/')) {
                const dt = new DataTransfer();
                dt.items.add(files[0]);
                document.getElementById('imageInput').files = dt.files;
                previewImage(files[0]);
            }
        });

        async function analyzeImage() {
            const input = document.getElementById('imageInput');
            const resultDiv = document.getElementById('result');

            if (!input.files[0]) {
                alert('请先选择一张宠物照片');
                return;
            }

            resultDiv.innerHTML = '<div class="result-section loading">🤖 AI正在智能分析宠物品种，请稍候...</div>';

            const formData = new FormData();
            formData.append('file', input.files[0]);

            try {
                const response = await fetch('/classify', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();

                if (result.success) {
                    displayResults(result.predictions);
                } else {
                    resultDiv.innerHTML = '<div class="result-section" style="background: #f8d7da; border-left-color: #dc3545;">❌ 识别失败: ' + result.error + '</div>';
                }
            } catch (error) {
                resultDiv.innerHTML = '<div class="result-section" style="background: #f8d7da; border-left-color: #dc3545;">❌ 网络错误: ' + error.message + '</div>';
            }
        }

        function displayResults(predictions) {
            const resultDiv = document.getElementById('result');
            let html = '<div class="result-section"><h3>🎯 品种识别结果 (中英文对照)</h3>';

            const medals = ['🥇', '🥈', '🥉', '🏅', '🎖️'];

            predictions.forEach((pred, index) => {
                const confidenceClass = pred.raw_confidence > 0.5 ? 'high' : 
                                      pred.raw_confidence > 0.3 ? 'medium' : 'low';

                html += '<div class="breed-item">';
                html += '<div style="display: flex; align-items: center; gap: 15px;">';
                html += '<span style="font-size: 24px;">' + medals[index] + '</span>';
                html += '<div class="breed-info">';
                html += '<div class="breed-chinese">' + pred.breed_chinese + '</div>';
                html += '<div class="breed-english">' + pred.breed_english + '</div>';
                html += '</div></div>';
                html += '<div class="confidence ' + confidenceClass + '">' + pred.confidence + '</div>';
                html += '</div>';
            });

            html += '<div style="margin-top: 20px; text-align: center; padding-top: 15px; border-top: 1px solid #ddd;">';
            html += '<button class="upload-btn" onclick="resetAnalysis()">🔄 识别其他照片</button>';
            html += '</div></div>';

            resultDiv.innerHTML = html;
        }

        function resetAnalysis() {
            document.getElementById('result').innerHTML = '';
            document.getElementById('imageInput').value = '';
            document.getElementById('imagePreview').style.display = 'none';
            document.getElementById('analyzeBtn').disabled = true;
            document.getElementById('uploadTitle').textContent = '📸 上传宠物照片进行品种识别';
            document.getElementById('uploadDesc').textContent = '支持拖拽上传或点击选择 (JPG, PNG, GIF)';
        }
    </script>
</body>
</html>
    ''')


@app.route('/health')
def health():
    return jsonify({
        'model_loaded': classifier.loaded,
        'supported_breeds': len(classifier.class_names) if classifier.loaded else 0
    })


@app.route('/classify', methods=['POST'])
def classify():
    if not classifier.loaded:
        return jsonify({'success': False, 'error': '模型未加载'})

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': '没有上传文件'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': '没有选择文件'})

    try:
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        predictions = classifier.predict(image)

        if predictions:
            return jsonify({'success': True, 'predictions': predictions})
        else:
            return jsonify({'success': False, 'error': '识别失败'})

    except Exception as e:
        return jsonify({'success': False, 'error': f'处理失败: {str(e)}'})


if __name__ == '__main__':
    print("=== 宠物品种智能识别系统启动 ===")
    print("支持中英文品种名称显示")
    if classifier.load_model():
        print("模型加载成功，启动Web服务...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("模型加载失败，请检查文件路径")
