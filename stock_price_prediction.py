import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn import metrics
import warnings
warnings.filterwarnings('ignore')
df=pd.read_csv("Tesla.csv")
df["Target"]=np.where(df['Close'].shift(-1)>df['Close'],1,0)
df=df[:-1]
X=df[['Open','High','Low','Volume']] 
y=df['Target']
scaler=StandardScaler()
X=scaler.fit_transform(X)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
models=[LogisticRegression(),SVC(kernel='rbf',probability=True),XGBClassifier(eval_metric='logloss')]
for model in models:
    model.fit(X_train,y_train)
    y_pred=model.predict(X_test)
    print("\n",model.__class__.__name__)
    print("Accuracy:",metrics.accuracy_score(y_test,y_pred))
plt.figure(figsize=(8,5))
sb.countplot(x=y)
plt.title("Stock Price Distribution")
plt.show()
open_price=float(input("Open price: "))
high_price=float(input("High price: "))
low_price=float(input("Low price: "))
volume=float(input("Volume: "))
sample=scaler.transform([[open_price,high_price,low_price,volume]])
prediction = models[2].predict(sample)
if prediction[0]==1:
    print("The model predicts the stock price will rise tomorrow.")
else:
    print("The model predicts the stock price will fall or stay the same tomorrow.")
    