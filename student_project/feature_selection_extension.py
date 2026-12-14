""" PHASE 2: FEATURE SELECTION EXENSION """

from student_project import load_data, preprocess_data, train_gb_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.base import clone

df = load_data("datasets/student-mat.csv")

df["at_risk"] = (df["G3"] < 10).astype(int)

#splitting data into training and testing sets
train_df, test_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df["G3"] < 10)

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


#preprocessing for feature selection
preprocessor = gb_model.named_steps["preprocessor"]
X_train_preprocessed = preprocessor.transform(X_train)
X_test_preprocessed = preprocessor.transform(X_test)

#identifying features after preprocessing
feature_names = preprocessor.get_feature_names_out()
print("number of features:", len(feature_names))



#finding feature importance
feature_importance = gb_model.named_steps["classifier"].feature_importances_

#selecting top 28 features
k = 28
scores = feature_importance
ranked_features = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
selected_features = ranked_features[:k]
print("Selected features:", feature_names[selected_features])

#reducing training and testing sets to selected features
X_train_selected = X_train_preprocessed[:, selected_features]
X_test_selected = X_test_preprocessed[:, selected_features]
print("reduced training shape:", X_train_selected.shape)
print("reduced testing shape:", X_test_selected.shape)

#training gb with selected features
gb_selected = clone(gb_model.named_steps["classifier"])
gb_selected.fit(X_train_selected, y_train)

#evaluating gb with selected features
gb_selected_pred = gb_selected.predict(X_test_selected)
gb_selected_probabilities = gb_selected.predict_proba(X_test_selected)[:, 1]

print("gb with selected features F1 Score:", f1_score(y_test, gb_selected_pred))
print("gb with selected features ROC AUC:", roc_auc_score(y_test, gb_selected_probabilities))
print("gb accuracy:", accuracy_score(y_test, gb_pred))
print("gb with selected features Accuracy:", accuracy_score(y_test, gb_selected_pred))