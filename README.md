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

<img src="screenshots/2.png" alt="PyTorch Image Models 저장소 복제 화면" width="600">

*그림 2. 원본 저장소를 복제하고 프로젝트 폴더로 이동한 화면이다.*

### 3. 패키지 설치 및 입력 준비

`requirements.txt`에 명시된 `torch`, `torchvision`, `numpy` 등의 패키지를 설치하였다. 추론 스크립트에 필요한 `pandas`도 추가로 설치하였다. 이후 `images` 폴더를 생성하고 새 이미지 5장을 넣었다.

```bat
pip install -r requirements.txt
mkdir images
pip install pandas
```

<img src="screenshots/3.png" alt="requirements.txt의 패키지를 설치하는 화면" width="600">

*그림 3. `requirements.txt`를 기준으로 패키지를 설치하는 화면이다.*

<img src="screenshots/4.png" alt="images 폴더 생성 및 pandas 설치 화면" width="600">

*그림 4. 입력 이미지 폴더를 생성하고 `pandas` 설치를 완료한 화면이다.*

### 4. MobileNetV3 모델 실행

`--model mobilenetv3_large_100`으로 분류 모델을 지정하였다. `--pretrained`로 사전 학습 가중치를 불러오고, `--device cpu`를 지정하여 CPU에서 실행하였다. `--topk 5`는 각 이미지에 대해 확률이 높은 클래스 5개를 출력하는 옵션이다.

```bat
python inference.py --data-dir ./images --model mobilenetv3_large_100 --pretrained --device cpu --topk 5 --workers 0 --batch-size 1
```

<img src="screenshots/5.png" alt="MobileNetV3 모델 생성과 이미지 분류 결과 앞부분" width="600">

*그림 5. `mobilenetv3_large_100` 모델을 불러오고 이미지 분류 결과를 출력한 화면이다.*

### 5. 이미지 5장 분류 결과

첨부한 실행 화면에 해당하는 두 번째 실행을 기준으로, 파일별 1순위 예측과 확률을 정리하였다. 확률은 백분율로 변환해 소수점 둘째 자리까지 표시하였다.

| 입력 파일 | 1순위 예측 | 예측 확률 |
| --- | --- | ---: |
| `images1.jpeg` | 얼룩말 (`zebra`) | 89.63% |
| `images2.jpeg` | 사모예드 (`Samoyed`) | 75.91% |
| `images3.jpeg` | 레서판다 (`lesser panda`) | 95.90% |
| `images4.jpeg` | 호랑이 (`tiger`) | 79.49% |
| `images5.jpeg` | 자이언트판다 (`giant panda`) | 91.56% |

<img src="screenshots/6.png" alt="레서판다와 호랑이, 자이언트판다의 분류 결과 화면" width="600">

*그림 6. `images3.jpeg`부터 `images5.jpeg`까지의 분류 결과를 확인한 화면이다.*

## 결과 고찰

새 가상환경을 사용하여 프로젝트에 필요한 패키지를 따로 설치하고 실행하는 과정을 익혔다. 소스코드는 그대로 사용하면서 `--model` 옵션으로 분류 모델을 선택할 수 있었다. 이미지별로 1순위 확률이 달랐으며, 예를 들어 레서판다는 95.90%였고 사모예드는 75.91%였다. 예측 레이블과 함께 확률을 확인하면 모델이 각 이미지에서 어느 클래스에 더 높은 확률을 부여했는지 비교할 수 있었다.
