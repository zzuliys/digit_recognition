import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import torch.nn.functional as F
import os

# 1. 加载 MNIST 数据集
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
testloader = DataLoader(testset, batch_size=64, shuffle=False)

# 2. 定义简单神经网络
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        # 卷积层1：输入1通道（灰度图），输出32通道，卷积核3x3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 卷积层2：输入32通道，输出64通道，卷积核3x3
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 池化层：2x2最大池化（减半尺寸）
        self.pool = nn.MaxPool2d(2, 2)
        # 全连接层1：卷积特征展平后输入
        self.fc1 = nn.Linear(64 * 7 * 7, 128)  # 7x7是池化两次后的尺寸
        # 全连接层2：输出10类（0-9）
        self.fc2 = nn.Linear(128, 10)
        # Dropout：防止过拟合
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # 卷积1 → ReLU → 池化：[batch,1,28,28] → [batch,32,14,14]
        x = self.pool(F.relu(self.conv1(x)))
        # 卷积2 → ReLU → 池化：[batch,32,14,14] → [batch,64,7,7]
        x = self.pool(F.relu(self.conv2(x)))
        # 展平特征图：[batch,64,7,7] → [batch,64*7*7=3136]
        x = x.view(-1, 64 * 7 * 7)
        # 全连接1 → ReLU → Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)  # 训练时随机丢弃50%神经元
        # 输出层（不激活，配合CrossEntropyLoss）
        x = self.fc2(x)
        return x

model = SimpleNN()

# 3. 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. 训练模型
num_epochs = 5
for epoch in range(num_epochs):
    running_loss = 0.0
    for i, (inputs, labels) in enumerate(trainloader, 0):
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if i % 100 == 99:
            print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}], Loss: {running_loss/100:.4f}")
            running_loss = 0.0

print("✅ 模型训练完成")

# 5. 测试与保存前十张预测结果
correct = 0
total = 0
save_dir = "./predictions"
os.makedirs(save_dir, exist_ok=True)

saved_count = 0

with torch.no_grad():
    for inputs, labels in testloader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # 保存前 5 张图片
        for j in range(inputs.size(0)):
            if saved_count >= 5:
                break
            img = inputs[j].squeeze().numpy()  # 转为 numpy
            pred_label = predicted[j].item()
            true_label = labels[j].item()

            plt.imshow(img, cmap='gray')
            plt.title(f"预测: {pred_label}, 实际: {true_label}")
            plt.axis('off')

            save_path = os.path.join(save_dir, f"{saved_count+1:02d}_pred{pred_label}_true{true_label}.png")
            plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
            plt.close()
            saved_count += 1

        if saved_count >= 5:
            break

print(f"🎯 测试集准确率: {100 * correct / total:.2f}%")
print(f"📁 已保存前 {saved_count} 张预测图片到：{save_dir}/")
