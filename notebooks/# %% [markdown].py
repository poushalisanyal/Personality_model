# %% [markdown]
# **Introduction**:Personality traits like extroversion and introversion shape how individuals interact with their social environments. This dataset provides insights into behaviors such as time spent alone, social event attendance, and social media engagement, enabling applications in psychology, sociology, marketing, and machine learning.

# %% [markdown]
# **Dataset link**: https://www.kaggle.com/datasets/rakeshkapilavai/extrovert-vs-introvert-behavior-data

# %% [markdown]
# **Dataset description**:
# 
# 1.**Time_spent_Alone**:Number of hours an individual typically spends alone daily.
# 2.**Stage_fear**:Whether the person experiences stage fear
# 3.**Social_event_attendance**:Frequency (scale 0-10) of attending social events.
# 4.**Going_outside**:How often the individual goes outside (scale 0-10).
# 5.**Drained_after_socializing**:Whether the individual feels drained after socializing.
# 6.**Friends_circle_size**:Number of close friends.
# 7.**Post_frequency**:Frequency of posting on social media.
# 8.**Personality**:Target variable: Introvert or Extrovert.

# %%
#Importing Libraries

import numpy as np #for numerical computing
import pandas as pd #for data analysis and data manipulation
import matplotlib.pyplot as plt #data visualization
import seaborn as sns #data visualization
from sklearn.model_selection import KFold #for cross validation
from sklearn.preprocessing import LabelEncoder #to convert categorical values into numerical values
from sklearn.model_selection import train_test_split #for training and testing
from sklearn.ensemble import RandomForestClassifier #Classifier Algorithm
from sklearn.linear_model import LogisticRegression #calssifier algorithm
from sklearn.svm import SVC #Classifier Algorithm
from sklearn.tree import DecisionTreeClassifier #Classifier Algorithmpi
from sklearn.ensemble import RandomForestClassifier #Classifier Algorithm
from sklearn.ensemble import AdaBoostClassifier #Classifier Algorithm
from xgboost import XGBClassifier #for classifier Algorithm
from sklearn.neural_network import MLPClassifier #Classifier Algorithm
from sklearn.metrics import confusion_matrix,recall_score,f1_score #evaluation of classification models
from sklearn.model_selection import cross_val_score #for cross validation
import time
import warnings
warnings.filterwarnings('ignore')

# %%
data=pd.read_csv(r'C:\Users\Acer\Desktop\personality_ml_project\data\personality_dataset.csv') #reading the csv file

# %%
data.isnull().sum() #finding the null values present in the dataset

# %%
data.shape #rows and columns in the dataset

# %%
data.head(3) #First 3 rows and columns of dataset

# %%
data.info() #information of the data

# %%
data.describe() #Description of the data

# %%
data['Time_spent_Alone']=data['Time_spent_Alone'].fillna(data['Time_spent_Alone'].mean())#filling the null values...when it is categorical data we will use mode and in numerical data we will use mean
data['Stage_fear']=data['Stage_fear'].fillna(data['Stage_fear'].mode()[0])
data['Social_event_attendance']=data['Social_event_attendance'].fillna(data['Social_event_attendance'].mean())
data['Going_outside']=data['Going_outside'].fillna(data['Going_outside'].mean())
data['Drained_after_socializing']=data['Drained_after_socializing'].fillna(data['Drained_after_socializing'].mode()[0])
data['Friends_circle_size']=data['Friends_circle_size'].fillna(data['Friends_circle_size'].mean())
data['Post_frequency']=data['Post_frequency'].fillna(data['Post_frequency'].mean())
data['Personality']=data['Personality'].fillna(data['Personality'].mode()[0])

# %%
data.isnull().sum() #how many null values are present in the dataset

# %%
correlation=data.corr(numeric_only=True) #finding the realtionship between different numerical values

# %%
correlation

# %% [markdown]
# Univariate Analysis

# %%
plt.figure(figsize=(5,5))
sns.histplot(data['Time_spent_Alone'],bins=10,kde=True)
plt.xlabel('Time_spent_Alone')
plt.ylabel('Frequency')
plt.grid(True)
plt.title('Distribution of Time_spent_Alone')

# %% [markdown]
# The Distribution of Time spent alone shows that most people don't want to spend time alone and the least people want to spend time alone is 6 hrs.

# %%
plt.figure(figsize=(5,5))
sns.countplot(x='Stage_fear',data=data)
plt.xlabel('Stage_fear')
plt.ylabel('Frequency')
plt.title('Distribution of Stage_fear')
plt.grid(True)
print('This plot shows that how many people are in stage fear')

# %% [markdown]
# This graph shows that most people don't have stage fear and some people do have stage fear i.e. more than 1400 people

# %%
plt.figure(figsize=(5,5))
sns.violinplot(x='Social_event_attendance',data=data)
plt.xlabel('Social_event_attendance')
plt.ylabel('Frequency')
plt.grid(True)

# %% [markdown]
# This violin plot shows that most people have 2 out of 10 as social event attendance i.e. most people don't like to attend social events.

# %%
plt.figure(figsize=(5,5))
sns.boxplot(x='Going_outside',data=data)
plt.xlabel('Going_outside')
plt.ylabel('Frequency')
plt.grid(True)

# %% [markdown]
# There is no outliers in this boxplot and most people like going outside

# %%
plt.figure(figsize=(5,5))
sns.countplot(x='Drained_after_socializing',data=data)
plt.xlabel('Drained_after_socializing')
plt.ylabel('Frequency')
plt.grid(True)

# %% [markdown]
# max people do not get drained after socializing but some people do i.e. more than 1400

# %%
plt.figure(figsize=(5,5))
sns.histplot(data['Friends_circle_size'],bins=10,kde=True)
plt.xlabel('Friends_circle_size')
plt.ylabel('Frequency')
plt.grid(True)

# %% [markdown]
# Most people have 2-4 people in their friend circle

# %% [markdown]
# **Bivariate Analysis**

# %%
plt.figure(figsize=(7,7))
sns.boxplot(x='Time_spent_Alone',y='Personality',data=data)
plt.xlabel('Personality')
plt.ylabel('Time_spent_Alone')
plt.title('Personality vs Time_spent_Alone')
plt.grid(True)

# %% [markdown]
# This boxplot shows the realtionship between personality and time spent alone. Introverts prefer spending time alone whether exteroverts don't like more spending alone.

# %%
sns.pairplot(data)

# %% [markdown]
# Pairplot shows the various graphs realted to dataset

# %%
sns.scatterplot(y='Time_spent_Alone',x='Drained_after_socializing',data=data)

# %% [markdown]
# The more they spend time alone, more they are drained after socializing.

# %%
sns.heatmap(correlation,annot=True,cmap='YlGnBu')
plt.title('Correlation Heatmap')

# %% [markdown]
# Here darker shades shows highly positive correlation like they are highly correleated. Lighter shades shows negative correlation i.e. if one variable is increasing other is decreasing.
# Here we can see that 'going outside' and 'post frequency' are highly correlated.

# %%
sns.jointplot(x='Friends_circle_size', y='Post_frequency', data=data, kind='reg')
plt.show()

# %% [markdown]
# This is the realtionship between 'post frequency' and 'friends circle size'. it is a linear realtionship means the more they have friend circle size, the more they have post frequency.

# %%
sns.jointplot(x='Social_event_attendance',y='Going_outside',data=data,kind='reg')

# %% [markdown]
# The above graoh shows that the people who are more likely to go outside, they are more likely to be present in social event as the graph shows linear realtionship.

# %%
data.head(2)

# %%
le = LabelEncoder() #Now converting the categorical values to numerical values for easier and more accurate interpretations
data['Drained_after_socializing']=le.fit_transform(data['Drained_after_socializing'])
data['Personality']=le.fit_transform(data['Personality'])
data['Stage_fear']=le.fit_transform(data['Stage_fear'])

# %%
data.head(2)

# %%
x=data.drop(columns=['Personality'],axis=1) #Now dividing the data into x and y
y=data['Personality']

# %% [markdown]
# Splitting the data into training and testing data

# %%
X_train,X_test,Y_train,Y_test=train_test_split(x,y,test_size=0.2,random_state=42)

# %%
models = {
    "LogisticRegression": LogisticRegression(max_iter=200),
    "RandomForest": RandomForestClassifier(n_estimators=100),
    "SVM": SVC(),
    "DecisionTree": DecisionTreeClassifier(),
    "AdaBoostClassifier":AdaBoostClassifier(),
    "Xgboost":XGBClassifier(),
    "MLP":MLPClassifier()
}

# %%
import mlflow
import mlflow.sklearn

# %%
mlflow.end_run()
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Personality_Model_Comparison")

for name, model in models.items():

    safe_name = name.replace(" ", "_")

    with mlflow.start_run(run_name=name):

        start_time = time.time()

        model.fit(X_train, Y_train)
        y_pred = model.predict(X_test)

        total_time = time.time() - start_time

        recall = recall_score(Y_test, y_pred, average="macro")
        f1 = f1_score(Y_test, y_pred, average="macro")
        cv_score = cross_val_score(model, X_train, Y_train, cv=5).mean()

        confusion = confusion_matrix(Y_test, y_pred)

        # Log metrics
        mlflow.log_metric("Recall", recall)
        mlflow.log_metric("F1_Score", f1)
        mlflow.log_metric("CV_Score", cv_score)
        mlflow.log_metric("Training_Time", total_time)

        # Log confusion matrix artifact
        filename = f"confusion_matrix_{safe_name}.txt"
        with open(filename, "w") as f:
            f.write(str(confusion))

        mlflow.log_artifact(filename)

        # Log model
        mlflow.sklearn.log_model(model, name=safe_name)

        print(f" {name} logged successfully!")


# %%
categories = ['Logistic Regression', 'Random Forest', 'SVM', 'Decision Tree', 'AdaBoost', 'XGB Classifier', 'MLP Classifier']
values = [0.9214285714285714, 0.9197860962566845, 0.9271758436944938, 0.8683274021352313, 0.9156193895870736, 0.9148936170212766, 0.9271758436944938]

bars = plt.bar(categories, values)

# Label on top of each bar with 3 decimal places
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height,
             f'{height:.3f}',   # formatted value as label
             ha='center', va='bottom', fontsize=9)

plt.xlabel('Models')
plt.title('F1 score')
plt.xticks(rotation=45)
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()  # Prevent label cutoff
plt.show()

# %% [markdown]
# **Observation**

# %% [markdown]
# **F1 Score**: According to F1 score we can see that SVM and MLP classifier have the best score followed by Logistic Regression.
# Least score has decision tree.

# %%
categories = ['Logistic Regression', 'Random Forest', 'SVM', 'Decision Tree', 'AdaBoost', 'XGB Classifier', 'MLP Classifier']
values = [0.001283884048461914,  0.0004565715789794922,  0.00034356117248535156, 0.0005664825439453125,  0.0011267662048339844, 0.004412174224853516,0.0006575584411621094]

bars = plt.bar(categories, values)

# Label on top of each bar with 3 decimal places
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height,
             f'{height:.3f}',   # formatted value as label
             ha='center', va='bottom', fontsize=9)

plt.xlabel('Models')
plt.title('Time taken by Models')
plt.xticks(rotation=45)
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()  # Prevent label cutoff
plt.show()

# %% [markdown]
# **Training time**: SVM takes the least time followed by random forest and decision trees.

# %% [markdown]
# **Conclusion**: For this classification task, SVM is the most accurate model, providing a good combination of high accuracy and reasonable computational cost. Random Forest also offers a balance of high accuracy and fast training time. The consistent high performance of these models across test confirms that the data preprocessing and feature engineering steps have successfully created a model which predicts who is introvert or extrovert.

# %%



