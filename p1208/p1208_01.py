import sklearn
from sklearn.model_selection import train_test_split
import tensorflow as tf 
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.linear_model import SGDClassifier

# 1. 데이터 불러오기
(train_data, train_label), (test_data, test_label) = keras.datasets.fashion_mnist.load_data()

# print(train_data)
# print(len(train_data))

# 로지스틱 회귀모델 - 머신러닝 
# 딥러닝 - 사진, 음성, 영상, 비정형화된 데이터 -> 데이터 분석하는 용도로 사용, 머신러닝보다 조금 늦음, 
# print(train_data.shape)
print(test_data.shape)

# 이미지 출력
fig,axs = plt.subplots(1,10,figsize=(10,10))
for i in range(10):
    axs[i].imshow(train_data[i],cmap='gray_r') # r : 반전으로 출력하라는 의미 
    axs[i].axis('off')  # 행으로 찍어라 라는 의미     
plt.show()

# 결과값
for i in range(10):
    print(train_label[i],end=' ')
# print(train_label[i] for i in range(10))
# print(train_label[:10])

# 2. 정규화 작업 
# 로지스틱 회귀 - 정규화작업 
# 0-255 색상으로 되어 있음
train_scaled = train_data / 255 

# 3. 2차원 배열을 1차원 배열로 변경 
# 48000장 28픽셀 x 28픽셀 : 2차원
# 48000장 784팍샐 : 1차원
train_scaled = train_scaled.reshape(-1,784)
print('-'*45)
print(train_scaled.shape)
# (60000, 784) 로지스틱, 딥러닝으로 분석 가능

# 4. 훈련데이터, 테스트데이터 분리
train_scaled,val_scaled,train_label,val_label = train_test_split(train_scaled,train_label, test_size=0.2, random_state=42)

#====================================
# 5. 딥러닝 dense 층 구성 
# 0-9 까지 총 10개 
# keras 기본충 : Dense 층 
dense = keras.layers.Dense(10,activation='softmax',input_shape=(784,))

# 6. 모델생성 
model = keras.Sequential([dense])
# categorical_crossentropy : 손실 함수 
# 0,1,2,3,...9 이런 형태가 아닌 윈핫인코딩으로 되어져 있어야함 
# 0000000000, 0000000010,000000100... 이런식으로 되어져 있어야함
model.compile(loss='sparse_categorical_crossentropy', metrics=['accuracy'])
print(train_label[:10])

# 모델훈련
# epochs=5 : 전체 훈련 데이터를 처음부터 끝까지 총 5번 반복해서 학습하라는 의미
model.fit(train_scaled,train_label,epochs=5)

# 8. 검증
loss,accuracy = model.evaluate(val_scaled,val_label)
print('정확도 : ',accuracy)
print('손실률 : ',loss)






