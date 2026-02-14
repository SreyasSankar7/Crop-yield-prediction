# 🌾 Crop Yield Prediction System

A machine learning project that predicts crop yield based on crop type, state, season, rainfall, cultivated area, and agricultural inputs.  
The project uses a full **scikit-learn pipeline** and is deployed using **Streamlit** for interactive predictions.

---

## 📌 Problem Statement
Crop yield depends on multiple factors such as climate, region, crop type, and input usage.  
This project aims to build a regression model that can estimate crop yield accurately using historical agricultural data.

---

## 🧠 Approach
1. Data Cleaning & EDA  
2. Feature Engineering  
   - Fertilizer per area  
   - Pesticide per area  
   - Log transformation for skewed features  
3. One-Hot Encoding for categorical variables  
4. Machine Learning Pipeline using `ColumnTransformer`  
5. Model training and evaluation  
6. Deployment using Streamlit  

---

## 🏗️ Model Architecture
- **Preprocessing**
  - Categorical: OneHotEncoder
  - Numerical: Passthrough
- **Model**
  - RandomForestRegressor

All preprocessing and modeling steps are wrapped inside a **single pipeline**.

---

## 📊 Evaluation Metrics
- R² Score  
- Mean Absolute Error (MAE)

The Random Forest model was selected after comparing multiple regression models.

---

## 🛠️ Tech Stack
- Python  
- Pandas, NumPy  
- Scikit-learn  
- Streamlit  

Run the Streamlit app

streamlit run deployment.py


## 🚀 How to Run the Project

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
