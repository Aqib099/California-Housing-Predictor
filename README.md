# 🏡 California Housing Value Predictor

## 🌟 Project Overview
This project is a Machine Learning pipeline designed to predict the median house value for districts in California using a variety of predictive modeling and data engineering techniques. The primary goal was to benchmark different regression models and fine-tune the best-performing one to achieve the lowest possible prediction error (RMSE).

## 📊 Key Features and Methodology
* **Problem:** Regression to predict the `median_house_value`.
* **Dataset:** California Housing Dataset (`housing.csv`).
* **Exploratory Data Analysis (EDA):** Performed to identify data distributions, correlations, and potential feature transformations.
* **Data Cleaning & Preprocessing:**
    * Handled missing values in the `total_bedrooms` feature.
    * Implemented a custom pipeline using a **`ColumnTransformer`** to handle numerical features (using `StandardScaler`) and categorical features (using `OneHotEncoder` for `ocean_proximity`).
* **Feature Engineering:** Created new combined features like `rooms_per_household` and a binned `income_cat` for stratified sampling.
* **Models Trained:** Linear Regression, Decision Tree Regressor, and a fine-tuned Random Forest Regressor.

## 🎯 Final Results (Random Forest Regressor)
After hyperparameter tuning, the **Random Forest Regressor** was selected as the final model.

| Metric | Value |
| :--- | :--- |
| **95% Confidence Interval for RMSE** | \$45,894 to \$49,774 |

This result represents the predicted range for the Root Mean Squared Error (RMSE) on the test set, indicating the typical dollar-value error in the predicted median house value.

## 🛠️ Installation and Setup
To run this project locally, you will need Python 3.7+ and the following libraries.

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/Aqib099/California-Housing-Predictor.git]
    cd California-Housing-Predictor
    ```
2.  **Install Dependencies:**
    ```bash
    pip install numpy pandas matplotlib scikit-learn jupyter scipy
    # Note: It's best practice to use a requirements.txt file, which you should consider creating.
    ```
3.  **Run the Notebook:**
    ```bash
    jupyter notebook Housing.ipynb
    ```

## 🚀 Future Work
* Integrate Deep Learning models (e.g., a simple Neural Network) for comparison.
* Implement a full MLOps workflow, including model versioning and deployment (e.g., using Flask/Streamlit).
* Perform more extensive feature selection and engineering to further reduce the RMSE.
