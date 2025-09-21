import torch
import torchvision.transforms as transforms
from PIL import Image
import torch.nn.functional as F
from breed_model import create_breed_model
import os


class BreedPredictor:
    def __init__(self, model_path, class_names_file):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 加载类别名称
        with open(class_names_file, 'r', encoding='utf-8') as f:
            self.class_names = [line.strip() for line in f.readlines()]

        # 加载模型
        self.model = create_breed_model(len(self.class_names)).to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        print(f"品种分类模型加载完成，支持{len(self.class_names)}个品种")

    def predict(self, image, top_k=3):
        """预测品种，返回top-k结果"""
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')

        # 预处理
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)

            # 获取top-k预测
            top_probs, top_indices = torch.topk(probabilities, top_k)

            results = []
            for i in range(top_k):
                breed_name = self.class_names[top_indices[0][i].item()]
                confidence = top_probs[0][i].item()
                results.append({
                    'breed': breed_name,
                    'confidence': confidence,
                    'percentage': f"{confidence * 100:.1f}%"
                })

        return results

    def get_breed_info(self, breed_name):
        """获取品种信息（可扩展的信息库）"""
        # 基础品种信息
        breed_info = {
            # 猫品种
            'Abyssinian': {'type': 'cat', 'size': 'medium', 'origin': 'Ethiopia'},
            'Bengal': {'type': 'cat', 'size': 'medium', 'origin': 'USA'},
            'Siamese': {'type': 'cat', 'size': 'medium', 'origin': 'Thailand'},
            'Persian': {'type': 'cat', 'size': 'medium', 'origin': 'Iran'},
            'Maine_Coon': {'type': 'cat', 'size': 'large', 'origin': 'USA'},
            'British_Shorthair': {'type': 'cat', 'size': 'medium', 'origin': 'UK'},

            # 狗品种
            'golden_retriever': {'type': 'dog', 'size': 'large', 'origin': 'Scotland'},
            'german_shepherd': {'type': 'dog', 'size': 'large', 'origin': 'Germany'},
            'beagle': {'type': 'dog', 'size': 'medium', 'origin': 'England'},
            'pug': {'type': 'dog', 'size': 'small', 'origin': 'China'},
            'chihuahua': {'type': 'dog', 'size': 'small', 'origin': 'Mexico'},
        }

        return breed_info.get(breed_name, {'type': 'unknown', 'size': 'unknown', 'origin': 'unknown'})
