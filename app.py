!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install -q kaggle
!pip install -q matplotlib pillow

from google.colab import files
print("🗳️ اختاري ملف kaggle.json بعد إنك حملتيه من حسابك على Kaggle (Account -> Create New API Token)")
uploaded = files.upload()
if 'kaggle.json' in uploaded:
    print('✅ تم رفع kaggle.json')
else:
    print('⚠️ لم يتم رفع kaggle.json — تأكدي أنك رفعت الملف الصحيح')

import os
os.makedirs('/root/.kaggle', exist_ok=True)
if 'kaggle.json' in uploaded:
    with open('/root/.kaggle/kaggle.json', 'wb') as f:
        f.write(uploaded['kaggle.json'])
    os.chmod('/root/.kaggle/kaggle.json', 0o600)


print('⬇️ جاري تنزيل بيانات Chest X-Ray Pneumonia من Kaggle — قد يستغرق عدة دقائق...')
!kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p /content --unzip

!ls -la /content
!ls -la /content/chest_xray

import shutil
src = '/content/chest_xray'
dst = '/content/chest_xray_dataset'
if os.path.exists(src) and not os.path.exists(dst):
    shutil.copytree(src, dst)
    print(f'✅ تم إنشاء {dst} من {src}')
else:
    print('مجلد البيانات موجود أو غير موجود — تحققي من التنزيل')
!find /content/chest_xray_dataset -maxdepth 2 -type d -print

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt

data_dir = "chest_xray_dataset"  
train_dir = f"{data_dir}/train"
val_dir = f"{data_dir}/val"


transform = transforms.Compose([
    transforms.Resize((224, 224)), 
    transforms.ToTensor(),         
    transforms.Normalize([0.5], [0.5])   
])

train_data = datasets.ImageFolder(train_dir, transform=transform)
val_data = datasets.ImageFolder(val_dir, transform=transform)

train_loader = torch.utils.data.DataLoader(train_data, batch_size=16, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_data, batch_size=16)


model = models.resnet18(pretrained=True)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)  


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


epochs = 3
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")


model.eval()
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in val_loader:
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

print(f"نسبة الدقة: {100 * correct / total:.2f}%")


torch.save(model.state_dict(), "xray_model.pth")
print("✅ تم حفظ الموديل")      

