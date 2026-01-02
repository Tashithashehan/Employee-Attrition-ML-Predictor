# 📊 Employee Attrition Prediction App

This project is a machine learning application designed to predict the likelihood of an employee leaving a company. It uses a **Scikit-Learn** pipeline (Logistic Regression/Random Forest) for the backend logic and **Streamlit** for the interactive user interface.



## 🚀 Overview
Employee attrition is a significant cost for businesses. This tool allows HR departments or managers to input specific employee data—such as education, joining year, city, and payment tier—to receive an instant prediction on whether that employee is likely to stay or leave, along with a confidence score.

## 🛠️ Features
* **Machine Learning Pipeline:** Includes automated preprocessing (Scaling and One-Hot Encoding) for seamless data handling.
* **Interactive UI:** Built with Streamlit for a clean, user-friendly experience.
* **Real-time Predictions:** Get instant feedback based on user input.
* **Robust Backend:** Integrated with `scikit-learn==1.6.1` to ensure high accuracy and version stability.

## 📂 Project Structure
* `streamlit_app.py`: The main application code.
* `employee_attrition_model.joblib`: The serialized pre-trained ML model.
* `requirements.txt`: List of dependencies required to run the app.
* `Classifications.ipynb`: The original Google Colab notebook used for EDA and training.

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/Employee-Attrition-ML-Predictor.git](https://github.com/YOUR_USERNAME/Employee-Attrition-ML-Predictor.git)
   cd Employee-Attrition-ML-Predictor

2.Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

3.Install dependencies:
pip install -r requirements.txt

4.Run the application:
streamlit run streamlit_app.py

📊 Dataset Features
The model makes predictions based on the following employee attributes:

Education: Bachelors, Masters, or PHD.
Joining Year: The year the employee joined the company.
City: Work location (Bangalore, Pune, or New Delhi).
Payment Tier: Categorical pay level (1, 2, or 3).
Age: Employee's current age.
Gender: Male or Female.
Ever Benched: Whether the employee has ever been without a project assignment.
Experience: Years of experience in the current domain.
