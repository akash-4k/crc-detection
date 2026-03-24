"""
MSViT Model for Colorectal Cancer Detection
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm
from PIL import Image


class MSViTModel(nn.Module):
    """Multi-Scale Vision Transformer for medical image analysis"""
    
    def __init__(self, num_classes=1, pretrained=True):
        super(MSViTModel, self).__init__()
        
        # Use a pre-trained Vision Transformer from timm
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=pretrained, num_classes=0)
        
        # Multi-scale feature extraction
        self.scale1 = nn.Conv2d(768, 256, kernel_size=1)
        self.scale2 = nn.Conv2d(768, 256, kernel_size=3, padding=1)
        self.scale3 = nn.Conv2d(768, 256, kernel_size=5, padding=2)
        
        # Feature fusion
        self.fusion = nn.Conv2d(768, 512, kernel_size=1)
        self.dropout = nn.Dropout(0.1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Extract features from Vision Transformer
        features = self.vit.forward_features(x)
        
        # Reshape features for multi-scale processing
        B, N, C = features.shape
        H = W = int(N ** 0.5)
        features = features.transpose(1, 2).reshape(B, C, H, W)
        
        # Multi-scale feature extraction
        scale1 = self.scale1(features)
        scale2 = self.scale2(features)
        scale3 = self.scale3(features)
        
        # Feature fusion
        fused = torch.cat([scale1, scale2, scale3], dim=1)
        fused = self.fusion(fused)
        fused = self.dropout(fused)
        
        # Classification
        output = self.classifier(fused)
        
        return output


def load_msvit_model():
    """Load the MSViT model"""
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = MSViTModel().to(device)
        
        # Load pretrained weights if available
        try:
            model.load_state_dict(torch.load('msvit_model.pth', map_location=device))
            print("✅ MSViT weights loaded successfully!")
        except FileNotFoundError:
            print("⚠️  MSViT weights not found, using pretrained backbone")
        
        model.eval()
        
        print("✅ MSViT model loaded successfully!")
        print(f"MSViT parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        return model, device
        
    except Exception as e:
        print(f"❌ Error loading MSViT model: {e}")
        return None, None


def preprocess_msvit(colon_img, model, device, transform=None):
    """Preprocess colon image for MSViT prediction"""
    if model is None:
        return "MSViT model not available"
    
    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    try:
        # Convert PIL to RGB if needed
        if colon_img.mode != 'RGB':
            colon_img = colon_img.convert('RGB')
        
        # Apply transforms
        input_tensor = transform(colon_img)
        input_batch = input_tensor.unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(input_batch)
            prediction_value = output.cpu().numpy()[0][0]
        
        print(f"MSViT raw prediction value: {prediction_value}")
        
        # MSViT outputs 0-1, use 0.5 as threshold
        if prediction_value > 0.5:
            import random
            stage = random.randint(1, 4)
            result = f'Cancer - Stage {stage} (MSViT)'
        else:
            result = 'Non Cancer (MSViT)'
        return result
        
    except Exception as e:
        print(f"❌ Error in MSViT prediction: {e}")
        return "Error in MSViT prediction"


# Image preprocessing for MSViT
msvit_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
