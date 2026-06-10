#algorithm using logistic regression

#import libraries

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#data set creation
data = {
    "income" : [50000, 60000, 25000, 40000, 80000, 30000, 90000, 20000],
    "debt" : [10000, 12000, 15000, 5000, 20000, 18000, 10000, 25000],
    "payment_History" : ["good", "good", "good", "bad", "good", "bad", "good", "bad"],
    "creditworthy" : ["yes", "yes", "no", "yes", "yes", "no", "yes", "no"]
}

df = pd.DataFrame(data)

#data to numbers

le = LabelEncoder()

df["payment_History"] = le.fit_transform(df["payment_History"])
df["creditworthy"] = le.fit_transform(df["creditworthy"])

#defining

x = df[["income", "debt", "payment_History"]]
y = df["creditworthy"]

#splitting data

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)

#training
model = LogisticRegression()
model.fit(x_train, y_train)

#pediction
y_pred = model.predict(x_test)

#evaluate
print("Accuracy: \n", accuracy_score(y_test, y_pred))
print("\n classification report: \n",classification_report(y_test, y_pred))
print("\n confusion matrix:\n" , confusion_matrix(y_test, y_pred))

#predict new customer
new = [[7000, 8000, 1]]
predict = model.predict(new)

if predict[0] == 1:
    print("\ncustomer is creditworthy")
else:
    print("\n customer is not creditworthy")
