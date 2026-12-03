# 오픈소스 프로젝트 실행 실습 보고서

## 문제 분석

이번 실습에서는 오픈소스 이미지 분류 프로젝트인 [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models)를 복제하여 실행하였다. 프로젝트에 필요한 패키지를 새 가상환경에 설치하고, `mobilenetv3_large_100`의 사전 학습 가중치를 사용하여 새로 준비한 이미지 5장을 분류하였다.

## 실습 목표

Conda 가상환경 생성부터 소스코드 복제, 패키지 설치, 모델 실행까지의 과정을 재현하고자 하였다. 또한 각 이미지의 예측 레이블과 확률을 확인하여 모델의 출력 결과를 해석하는 것을 목표로 하였다.

## 실습 내용

### 1. 가상환경 생성

Anaconda Prompt에서 Python 3.12를 사용하는 `assignment` 가상환경을 만들고 활성화하였다. 명령 프롬프트의 접두사가 `(base)`에서 `(assignment)`로 바뀐 것을 확인하였다.

```bat
conda create -n assignment python=3.12
conda activate assignment
```

<img width="1398" height="1138" alt="1" src="https://github.com/user-attachments/assets/c1a78c2d-87c3-40df-b790-6955172e0f0f" />


*그림 1. `assignment` 가상환경을 생성하고 활성화한 화면이다.*

### 2. 프로젝트 복제

`git clone`으로 원본 저장소를 다시 복제하고 `pytorch-image-models` 폴더로 이동하였다.

```bat
git clone https://github.com/huggingface/pytorch-image-models.git
cd pytorch-image-models
```

<img width="1380" height="516" alt="2" src="https://github.com/user-attachments/assets/bc8e72cf-0227-492b-b52f-bd909707aae3" />


*그림 2. 원본 저장소를 복제하고 프로젝트 폴더로 이동한 화면이다.*

### 3. 패키지 설치 및 입력 준비

`requirements.txt`에 명시된 `torch`, `torchvision`, `numpy` 등의 패키지를 설치하였다. 추론 스크립트에 필요한 `pandas`도 추가로 설치하였다. 이후 `images` 폴더를 생성하고 새 이미지 5장을 넣었다.

```bat
pip install -r requirements.txt
mkdir images
pip install pandas
```

<img width="1380" height="944" alt="3" src="https://github.com/user-attachments/assets/f21c3720-008b-4b5c-a5f5-40eb0d4266ad" />


*그림 3. `requirements.txt`를 기준으로 패키지를 설치하는 화면이다.*

<img width="1386" height="696" alt="4" src="https://github.com/user-attachments/assets/9f342857-8f8c-47ad-9da9-0c1c4cfcfe7b" />

*그림 4. 입력 이미지 폴더를 생성하고 `pandas` 설치를 완료한 화면이다.*

### 4. MobileNetV3 모델 실행

`--model mobilenetv3_large_100`으로 분류 모델을 지정하였다. `--pretrained`로 사전 학습 가중치를 불러오고, `--device cpu`를 지정하여 CPU에서 실행하였다. `--topk 5`는 각 이미지에 대해 확률이 높은 클래스 5개를 출력하는 옵션이다.

```bat
python inference.py --data-dir ./images --model mobilenetv3_large_100 --pretrained --device cpu --topk 5 --workers 0 --batch-size 1
```

<img width="1410" height="1614" alt="5" src="https://github.com/user-attachments/assets/dcae5a49-ffdd-4e4a-9eac-7bac43ef7f79" />


*그림 5. `mobilenetv3_large_100` 모델을 불러오고 이미지 분류 결과를 출력한 화면이다.*

### 5. 이미지 5장 분류 결과

첨부한 실행 화면에 해당하는 두 번째 실행을 기준으로, 파일별 1순위 예측과 확률을 정리하였다. 확률은 백분율로 변환해 소수점 둘째 자리까지 표시하였다.

| 입력 파일 | 1순위 예측 | 예측 확률 |
| --- | --- | ---: |
| <img width="502" height="610" alt="images1" src="https://github.com/user-attachments/assets/5cc08d2b-67a0-4ea0-ab20-8732f141bdd6" />
 | 얼룩말 (`zebra`) | 89.63% |
| <img width="485" height="412" alt="images2" src="https://github.com/user-attachments/assets/e4327221-0671-4b31-b2ce-7bf8f64a4d82" />
| 사모예드 (`Samoyed`) | 75.91% |
| <img width="451" height="679" alt="images3" src="https://github.com/user-attachments/assets/3082f0f8-94a7-469d-87c5-9e1912e50942" />
 | 레서판다 (`lesser panda`) | 95.90% |
| <img width="365" height="261" alt="images4" src="https://github.com/user-attachments/assets/a3a7a4d2-4e99-4b3e-bf83-062b43102d8c" />
 | 호랑이 (`tiger`) | 79.49% |
| <img width="639" height="452" alt="images5" src="https://github.com/user-attachments/assets/7323589e-7871-4670-9575-d5fdc4a510e7" />
 | 자이언트판다 (`giant panda`) | 91.56% |

<img src="screenshots/6.png" alt="레서판다와 호랑이, 자이언트판다의 분류 결과 화면" width="600">

<img width="1394" height="1588" alt="6" src="https://github.com/user-attachments/assets/52656ec8-190e-439c-9293-78400713b802" />


## 결과 고찰

새 가상환경을 사용하여 프로젝트에 필요한 패키지를 따로 설치하고 실행하는 과정을 익혔다. 소스코드는 그대로 사용하면서 `--model` 옵션으로 분류 모델을 선택할 수 있었다. 이미지별로 1순위 확률이 달랐으며, 예를 들어 레서판다는 95.90%였고 사모예드는 75.91%였다. 예측 레이블과 함께 확률을 확인하면 모델이 각 이미지에서 어느 클래스에 더 높은 확률을 부여했는지 비교할 수 있었다.
