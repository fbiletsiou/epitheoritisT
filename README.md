# epitheoritisT
This is a small project with the goal of detecting when a SMS text is legitimate or spam with the use of AI


To run the training:
python src/train.py --data data/sms_spam.csv --epochs 5


To test a few messages:
python src/predict.py

# SMS Spam Detector (TensorFlow)

Simple TensorFlow model to classify SMS as spam or ham.

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/train.py --data data/sms_spam.csv --epochs 5
python src/predict.py
