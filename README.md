This project predicts loan eligibility using a Logistic Regression model, helping determine whether a loan application will be approved based on applicant information such as income, credit history, and property area. The workflow includes handling missing values, encoding categorical features, splitting data into training and testing sets, and training the model. Model performance is evaluated using accuracy, confusion matrix, and classification report, with a blue heatmap visualization of the confusion matrix for better interpretation of results.Technologies Used

Python

Pandas

Scikit-learn

Matplotlib

Seaborn
Dataset

The model uses a training dataset (Loan_Train.csv)

The dataset must contain the target column Loan_Status (Y for approved, N for not approved)

How It Works

Load and clean the dataset

Handle missing values

Encode categorical features

Split data into training and testing sets

Train Logistic Regression model

Evaluate model performance

Visualize confusion matrix
