# Car Price Prediction Using Random Forest Regressor

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)
![Task](https://img.shields.io/badge/Task-Regression-success)

## 1. Project Title
**Car Price Prediction Using Random Forest Regressor**

## 2. Project Overview
A supervised machine learning project that estimates the selling price of a used car in India. It covers data analysis, preprocessing, model training, evaluation and prediction. Full work: [the notebook](<Car Price Prediction using random forest regressor.ipynb>).

## 3. Problem Statement
Used car prices vary with model, age, usage and specifications. Sellers need a data-based estimate: overpricing delays a sale and underpricing loses money.

## 4. Project Objectives
- Explore and clean the data.
- Build a leakage-safe pipeline.
- Train, tune and evaluate a Random Forest Regressor.
- Save the model and predict prices for new cars.

## 5. Dataset Description
`cardekho_imputated.csv` contains 15,411 used car listings. After removing duplicates and 0-seat records, 15,242 remain. There are no missing values. The target is `selling_price`.

## 6. Feature Description Table
| Feature | Type | Description |
|---|---|---|
| car_name | Categorical | Brand and model |
| brand | Categorical | Manufacturer |
| model | Categorical | Model name |
| vehicle_age | Numerical | Years since purchase |
| km_driven | Numerical | Distance driven |
| seller_type | Categorical | Dealer, Individual or Trustmark Dealer |
| fuel_type | Categorical | Petrol, Diesel, CNG, LPG or Electric |
| transmission_type | Categorical | Manual or Automatic |
| mileage | Numerical | Kilometres per litre |
| engine | Numerical | Capacity in cc |
| max_power | Numerical | Power in bhp |
| seats | Numerical | Seating capacity |
| **selling_price** | Target | Listed price in ₹ |

## 7. Technologies Used
| Tool | Purpose |
|---|---|
| Python, Jupyter | Development |
| Pandas, NumPy | Data handling |
| Matplotlib, Seaborn | Visualisation |
| scikit-learn | Pipeline, model, tuning, metrics |
| Joblib | Model saving |

## 8. Machine Learning Workflow
Load → Inspect → Explore → Clean → Split 80/20 → Encode in pipeline → Train → Tune → Evaluate → Save → Predict

## 9. Random Forest Algorithm Explanation
A decision tree predicts a price by asking a series of yes/no questions. A Random Forest trains many trees, each on a random sample of rows drawn with replacement (bootstrap sampling, or bagging). Each split can also be limited to a random subset of features. The forest averages the trees' predictions, which reduces the variance of a single tree.

## 10. Exploratory Data Analysis
Prices are strongly right-skewed. Maximum power and engine size rise with price, and median price falls with age from 2 years onward.

![Selling price distribution](images/selling_price_distribution.png)
![Vehicle age analysis](images/vehicle_age_analysis.png)
![Correlation heatmap](images/correlation_heatmap.png)

## 11. Data Preprocessing
- Removed the index column `Unnamed: 0`, duplicate records and 0-seat rows.
- Target encoding (cross-fitted) for `car_name`, `brand` and `model`.
- One-hot encoding for seller, fuel and transmission type.
- No scaling, since trees do not need it.
- All encoding is inside a `Pipeline` to prevent leakage.

## 12. Model Development
The data is split 80/20 with `random_state=42` (12,193 training and 3,049 test cars). The baseline is a 100-tree Random Forest.

## 13. Hyperparameter Tuning
`RandomizedSearchCV` tried 8 combinations with 5-fold cross-validation on training data. Its best setting:

| Parameter | Value |
|---|---|
| `n_estimators` | 120 |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 1 |
| `max_features` | 0.5 |
| `max_depth` | None |

| Metric | Baseline | Tuned |
|---|---|---|
| CV R2 | 0.8865 | 0.8703 |
| CV MAE | ₹98,217 | ₹98,267 |
| CV RMSE | ₹291,595 | ₹310,710 |
| Test R2 | 0.8696 | 0.9203 |
| Test MAE | ₹99,732 | ₹98,013 |
| Test RMSE | ₹325,325 | ₹254,375 |

**The baseline is the final model** because it has the higher cross-validation R². The tuned model did better on this test set, but the test set is not used to choose the model. This gap shows how much one split can change R².

## 14. Model Evaluation
Final model on the test set:

| Metric | Value | Meaning |
|---|---|---|
| MAE | ₹99,732 | Average size of the error |
| MSE | 105,836,595,974 (₹²) | Average squared error |
| RMSE | ₹325,325 | Error measure that penalises large misses |
| R² | 0.8696 | Share of price variation explained |

![Actual vs predicted](images/actual_vs_predicted.png)
![Residual distribution](images/residual_distribution.png)
![Residuals vs predicted](images/residuals_vs_predicted.png)

## 15. Feature Importance
| Rank | Feature | Importance |
|---|---|---|
| 1 | `max_power` | 0.544 |
| 2 | `vehicle_age` | 0.111 |
| 3 | `mileage` | 0.110 |
| 4 | `car_name` | 0.081 |
| 5 | `model` | 0.073 |
| 6 | `km_driven` | 0.050 |
| 7 | `brand` | 0.020 |
| 8 | `engine` | 0.007 |
| 9 | `seats` | 0.002 |
| 10 | `seller_type` | 0.001 |

![Feature importance](images/feature_importance.png)

Related features share importance, and importance does not prove cause.

## 16. Sample Price Prediction
| Car | Age | Km driven | Fuel | Predicted price |
|---|---|---|---|---|
| Maruti Swift | 5 | 40,000 | Petrol | ₹417,830 |
| Hyundai Creta | 4 | 50,000 | Diesel | ₹1,163,967 |
| Toyota Innova | 6 | 80,000 | Diesel | ₹1,120,720 |

```python
import joblib
import pandas as pd

model = joblib.load("models/random_forest_car_price_model.pkl")

car = pd.DataFrame([{
    "car_name": "Maruti Swift", "brand": "Maruti", "model": "Swift",
    "vehicle_age": 5, "km_driven": 40000, "seller_type": "Individual",
    "fuel_type": "Petrol", "transmission_type": "Manual",
    "mileage": 20.4, "engine": 1197, "max_power": 81.8, "seats": 5,
}])

print(f"Predicted price: ₹{model.predict(car)[0]:,.0f}")
```
Only load `.pkl` files you trust.

## 17. Project Structure
```
Used-Car-Price-Prediction/
├── dataset/
│   └── cardekho_imputated.csv
├── images/
│   ├── actual_vs_predicted.png
│   ├── brand_vs_price.png
│   ├── categorical_distributions.png
│   ├── categorical_vs_price.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── numerical_distributions.png
│   ├── numerical_vs_price.png
│   ├── power_transmission_price.png
│   ├── residual_distribution.png
│   ├── residuals_vs_predicted.png
│   ├── selling_price_distribution.png
│   └── vehicle_age_analysis.png
├── models/
│   └── random_forest_car_price_model.pkl
├── Car Price Prediction using random forest regressor.ipynb
├── README.md
└── requirements.txt
```

## 18. Installation and Setup
Requires Python 3.12 or newer.
```bash
git clone https://github.com/<your-username>/Used-Car-Price-Prediction.git
cd Used-Car-Price-Prediction
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 19. How to Run the Project
```bash
jupyter notebook "Car Price Prediction using random forest regressor.ipynb"
```
Choose **Run All**. The notebook recreates the images and the model.

## 20. Results and Discussion
The final forest explains about 89% of price variation in cross-validation and 87% on the test set, with an average test error of about ₹99,732. `max_power` is by far the most important feature. Errors are larger in rupees for expensive cars.

## 21. Limitations
- Prices are listing prices, not confirmed sales.
- No city, condition, accident or ownership information.
- Few examples of luxury and rare models.
- R² changes noticeably with the data split.

## 22. Future Scope
Add more car history and location data, use repeated cross-validation, predict price ranges, retrain on recent listings and build a web app.

## 23. Conclusion
The project delivers a reproducible pipeline from raw data to a saved price prediction model. Its estimates are a starting point for pricing and do not replace an inspection.

## 24. Author Information

**Swargashri Shit**

B.Tech in Information Technology  
Government College of Engineering and Ceramic Technology (GCECT), Kolkata

LinkedIn: [My Profile](https://www.linkedin.com/in/swargashri-shit-52b910376)

GitHub: [My Profile](https://github.com/swargashri2005-stack)

