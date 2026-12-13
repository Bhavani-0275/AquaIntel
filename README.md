💧 AquaIntel – Water Quality Prediction System

A Machine Learning Based Web Application for Drinking Water Quality Prediction

📌 About the Project

AquaIntel is a machine learning-based web application developed to predict drinking water quality using different water quality parameters.

Clean and safe drinking water is essential for human health. However, understanding water quality can be difficult without proper analysis.

AquaIntel makes this process easier by using a Machine Learning algorithm called Random Forest to analyze water quality parameters and generate predictions through a simple web application.

🎯 Objectives

* Predict drinking water quality using Machine Learning.
* Make water quality analysis easier and user-friendly.
* Process and analyze water quality datasets.
* Display useful statistical information.
* Connect a Machine Learning model with a web application.

✨ Key Features

* Water Quality Prediction: Predicts water quality based on user-provided parameters.
* Machine Learning: Uses the Random Forest algorithm.
* Data Processing: Processes data using Pandas and NumPy.
* Feature Scaling: Applies a trained scaler to input data.
* Feature Importance: Displays information about important prediction parameters.
* Statistical Insights: Provides useful dataset statistics.
* Web Interface: Offers a simple interface using Flask and HTML.

🛠️ Technologies Used

Technology	Purpose
Python	Programming language
Flask	Web application framework
Scikit-learn	Machine Learning
Random Forest	Prediction algorithm
Pandas	Data processing
NumPy	Numerical calculations
HTML	Web page structure
CSS	Web page styling
JSON	Storing statistical information
CSV	Dataset storage
Git & GitHub	Version control

🤖 How Does It Work?

1. Dataset: The system uses a water quality dataset stored in CSV format.
2. Preprocessing: The data is processed using Pandas and NumPy.
3. Model Training: A Random Forest algorithm is trained using the prepared dataset.
4. Model Storage: The trained model and scaler are saved as files.
5. User Input: Users enter water quality parameters through the web interface.
6. Prediction: The Flask application sends the processed input to the trained model.
7. Result: The application displays the predicted water quality result.

📂 Project Structure

AquaIntel/
│
├── app.py
├── model.py
├── model.pkl
├── scaler.pkl
├── requirements.txt
├── feature_importance.json
├── stats.json
├── water_quality_dataset.csv
│
└── templates/
    ├── index.html
    └── village.html

📁 File Descriptions

File	Description
app.py	Runs the Flask application
model.py	Contains machine learning code
model.pkl	Saved trained model
scaler.pkl	Saved feature scaler
requirements.txt	Required Python libraries
feature_importance.json	Feature importance information
stats.json	Statistical information
water_quality_dataset.csv	Water quality dataset
index.html	Main web page
village.html	Additional web page

⚙️ Installation and Setup

Follow these steps to run the project locally.

Step 1: Clone the Repository

git clone https://github.com/Bhavani-0275/AquaIntel.git

Step 2: Open the Project Folder

cd AquaIntel

Step 3: Install Dependencies

pip install -r requirements.txt

Step 4: Run the Application

python app.py

Step 5: Open in Browser

http://127.0.0.1:5000/

📖 Learning Outcomes

By developing this project, we gained practical knowledge of:

* Python programming.
* Machine Learning fundamentals.
* Random Forest classification.
* Data preprocessing.
* Model training and prediction.
* Flask web development.
* Integrating Machine Learning with web applications.
* GitHub repository management.

🚀 Future Enhancements

* Real-time water quality monitoring.
* Improved prediction accuracy using additional datasets.
* Interactive charts and visualizations.
* Mobile-friendly user interface.
* More detailed water quality analysis.

⚠️ Disclaimer

AquaIntel is an educational Machine Learning project. Its predictions depend on the dataset and trained model. It is not a substitute for certified laboratory testing or official drinking water safety assessments.

👩‍💻 Developer

Bhavani Thota

Computer Science and Engineering (IoT)

Hyderabad, Telangana, India

* GitHub: https://github.com/Bhavani-0275
* Project Repository: https://github.com/Bhavani-0275/AquaIntel
* LinkedIn: https://linkedin.com/in/bhavani-thota

⸻

⭐ If you find this project interesting, feel free to explore the repository!

Thank you for visiting AquaIntel! 💧
