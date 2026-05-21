import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

df = pd.read_csv('dataset.csv')
print(df.head())                    #this will load datset

print(df.info())
print(df.describe())
print(df.isnull().sum())            #Column names, Missing values, Average values, Data types

# DATA VISUALIZATION
#graph-1 (hours studied vs final score)
sns.scatterplot(x='Hours_Studied', y='Final_Score', data=df)
plt.show()                          #More study hours usually increase marks.

#graph-2 (correlation_heatmap)
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()                          #Which features affect scores most.

#features(input)
X = df[['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Marks']]
#target(output)
y = df['Final_Score']

#Split Dataset
#Training data teaches the model. Testing data checks performance.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

#Train Machine Learning Model
model = LinearRegression()
model.fit(X_train, y_train)             #The model learns patterns from the data.