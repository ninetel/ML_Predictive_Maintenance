## Exploratory Data Analysis

### Correlation Heatmap

![Correlation Heatmap](plots/correlation_heatmap.png)

### Failure Class Balance

![Failure Class Balance](plots/failure_class_balance.png)

### Product Quality Distribution

![Product Quality](plots/product_quality.png)

## Model Training & Evaluation

### XGBoost Feature Importance

![XGBoost Feature Importance](plots/xgb_feature_importance.png)

### Performance Summary

- **Random Forest**

  - Accuracy: **98%**
  - Precision (failure class): **0.84**
  - Recall (failure class): **0.59**
  - F1-score (failure class): **0.69**

- **XGBoost**
  - Accuracy: **98%**
  - Precision (failure class): **0.81**
  - Recall (failure class): **0.64**
  - F1-score (failure class): **0.72**
  - Tuned with `n_estimators=100`, `max_depth=4`, `learning_rate=0.1`

### Insights

- **XGBoost** slightly outperforms Random Forest in identifying machine failures.
- **Torque** and **Tool Wear** are the most influential features.
- **Product Type** has moderate predictive power.
- Class imbalance affects recall—future work could include SMOTE or cost-sensitive learning.

## Docker Deployment

### Build the Image

```bash
docker build -t predictive-maintenance .
```

## Run the container

docker run -p 8000:8000 predictive-maintenance
