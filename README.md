🔐 Real-Time Fraud Detection System
A production-ready fraud detection pipeline that detects suspicious financial transactions using Machine Learning models like Logistic Regression and Random Forest, deployed via a FastAPI backend.
Built for real-time prediction, scalability, and interview demonstration.

📌 Key Features


🚀 Real-time fraud prediction API


🤖 Dual-model system (Logistic Regression + Random Forest)


📊 Automatic model comparison & best model selection


⚡ FastAPI backend with interactive Swagger UI


🔍 Risk-level classification (Low / Medium / High)


📦 Batch prediction support (up to 1000 transactions)


🧠 Interview-ready explanations included



🛠️ Tech Stack


Python


FastAPI


Scikit-learn


Pandas / NumPy


Uvicorn



📁 Project Structure
fraud_detection/├── train_model.py          # Data generation, preprocessing, training├── app/│   └── main.py            # FastAPI backend├── models/                # Saved models (generated after training)│   ├── fraud_model.pkl│   ├── lr_model.pkl│   ├── rf_model.pkl│   ├── scaler.pkl│   └── feature_names.pkl├── requirements.txt└── README.md

🚀 Quick Start
1️⃣ Install Dependencies
pip install -r requirements.txt
2️⃣ Train the Models
python train_model.py
3️⃣ Start the API Server
uvicorn app.main:app --reload --port 8000
4️⃣ Open API Docs
http://localhost:8000/docs

📊 Model Performance
MetricLogistic RegressionRandom ForestPrecision0.690.79Recall0.860.86F1-Score0.770.82ROC-AUC0.960.97
✅ Random Forest selected as final model

⭐ Why Recall Matters Most
Recall = True Positives / (True Positives + False Negatives)
In fraud detection:


❌ Missing fraud (False Negative) → Financial loss 💸


⚠️ False alert (False Positive) → Minor inconvenience


👉 So we maximize Recall to catch as many fraud cases as possible.

🎯 Risk Classification
ProbabilityRisk LevelAction< 30%🟢 LOWAllow transaction30–70%🟡 MEDIUMManual review≥ 70%🔴 HIGHBlock transaction

🔌 API Endpoints
🔹 POST /predict
Predict fraud for a single transaction
Input Example:
{  "V1": -1.36,  "V2": 0.27,  "V3": 2.54,  "Amount": 149.62,  "Time": 0.0,  "model_choice": "rf"}

🔹 POST /predict/batch


Supports up to 1000 transactions



🔹 GET /health


Check if API is running



🔹 GET /model/info


View model details and thresholds



📦 Dataset
This project uses simulated data based on the structure of the:
👉 Credit Card Fraud Detection Dataset (Kaggle)
To use real dataset:
df = pd.read_csv("creditcard.csv")

🔮 Future Improvements


📈 Add Deep Learning models (LSTM / Autoencoders)


🌐 Deploy API on cloud (AWS / Render)


📊 Add dashboard for fraud analytics


🔐 Improve security & monitoring



👨‍💻 Author
Varsha S

