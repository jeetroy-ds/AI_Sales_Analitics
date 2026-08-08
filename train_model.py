import pandas as pd
from sklearn.model_selection import train_test_split
from utils.data_loader import load_dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

#load dataset
df=load_dataset("data/sales.csv")
print(df.head())

#Target
df["Target"]=(df["Profit"]>0).astype(int)
print(df["Target"].head(10))


drop_columns=[
    "Row ID",
    "Order ID",
    "Customer ID",
    "Customer Name",
    "Product ID",
    "Product Name",
    "Profit","Target","Order Date",
    "Ship Date",
    "Country",
    "City"
]

#X , y variable
X=df.drop(columns=drop_columns)
y=df["Target"]
print(X.select_dtypes(include="object").columns)

#one hot encoding(to convert text into numbers)
X=pd.get_dummies(
    X,
    columns=['Ship Mode', 'Segment', 'State', 'Region', 'Category', 'Sub-Category'],
    drop_first=True
)
print(X.shape)

#converting boolean to int
bool_col=(X.select_dtypes(include="bool").columns)
X[bool_col]=X[bool_col].astype(int)
print(X.head())

#train test split
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)
print("X train shape",X_train.shape)
print("X test shape",X_test.shape)
print("y train shape",y_train.shape)
print("y test shape",y_test.shape)

#trainning model
model=RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

#accuracy score
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)
print("Accuracy Score :",accuracy)

#confusion matrix
cm=confusion_matrix(y_test,y_pred)
print("confusion matrix ",cm)

#Overall Performance :296 + 81 + 38 + 1584 = 1999
#Correct predictions : 296 + 1584 = 1880
#Accuracy : 1880 / 1999 = 94.05%

#classification report
print( "Classification report :",classification_report(y_test,y_pred))







