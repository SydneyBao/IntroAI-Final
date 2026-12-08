""" PHASE 2: NEURAL NETWORK EXENSION """

from student_project.student_project import load_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score
from student_project.student_project import train_gb_pipeline
from sklearn.neural_network import MLPClassifier

df = load_data("datasets/student-mat.csv")

df["at_risk"] = (df["G3"] < 10).astype(int)

#splitting data into training and testing sets
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["G3"] < 10)

#separating features and target
X_train = train_df.drop(columns=["G1","G2","G3", "at_risk"])
y_train = train_df["at_risk"]
X_test = test_df.drop(columns=["G1","G2","G3", "at_risk"])
y_test = test_df["at_risk"]

#training baseline gradient boosting model
gb_model = train_gb_pipeline(X_train, y_train)

#evaluating baseline model
gb_pred = gb_model.predict(X_test)
gb_probabilities = gb_model.predict_proba(X_test)[:, 1]

print("Gradient Boosting F1 Score:", f1_score(y_test, gb_pred))
print("Gradient Boosting ROC AUC:", roc_auc_score(y_test, gb_probabilities))


#preprocessing for neural network
preprocessor = gb_model.named_steps["preprocessor"]
X_train_preprocessed = preprocessor.transform(X_train)
X_test_preprocessed = preprocessor.transform(X_test)

#creating and training neural network
model = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42)
model.fit(X_train_preprocessed, y_train)

#evaluating neural network
nn_pred = model.predict(X_test_preprocessed)
nn_probabilities = model.predict_proba(X_test_preprocessed)[:, 1]

print("Neural Network F1 Score:", f1_score(y_test, nn_pred))
print("Neural Network ROC AUC:", roc_auc_score(y_test, nn_probabilities))