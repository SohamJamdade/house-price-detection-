import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt\

#load dataset
df = pd.read_csv('housing.csv')  # Assuming the dataset is in CSV format

# Select features and target variable
X = df[['num_rooms', 'size_sqft', 'location_score']]  # Example features
y = df['price']  # Target variable
print(df.columns)

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_predict = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, y_predict)
r2 = r2_score(y_test, y_predict)
print("Mean Squared Error:", mse)
print("R^2 Score:", r2)

# Plotting Actual vs Predicted prices
plt.scatter(y_test, y_predict)
plt.xlabel ("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
plt.show()


