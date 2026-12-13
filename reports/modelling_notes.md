1. What the pipeline does
First, the pipeline splits our data into 5,634 rows for training and 1,409 rows for testing, then cleans and prepares the features. From there, it trains and fine-tunes three models—Logistic Regression, Decision Tree, and Random Forest—comparing them against a basic baseline. Finally, it saves the top-performing model (churn_model.joblib) along with its evaluation reports.
2. Why class weights were tuned
Because only 26.5% of the customers in our dataset actually churned (while 73.5% stayed), the data is heavily skewed. Adjusting the class weights tells the model to pay closer attention to that smaller group of churners. This boosts recall, helping us catch more at-risk customers before they leave.
3. Which model won and its numbers
Random Forest came out on top and was chosen as our final model. On the test set, it achieved an F1 score of 0.633 (very close to its cross-validation F1 of 0.636), along with a strong recall of 0.797, precision of 0.525, overall accuracy of 0.754, and an ROC-AUC of 0.843.
4. Which model overfits most
Random Forest also showed the most overfitting, with a 0.054 drop between its training F1 (0.690) and cross-validation F1 (0.636). For comparison, the Decision Tree had a much smaller gap of 0.023, while Logistic Regression barely overfit at all with a tiny gap of 0.005.
