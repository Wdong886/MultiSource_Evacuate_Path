import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

# Load the Excel file
file_path = r'D:\博士\IMU定位\final\PersonDeadReckoning\data\1\1_combined_excel.xlsx'  # Update with your file path
df = pd.read_excel(file_path, sheet_name='Sheet1', engine='openpyxl')

# Assuming the target variable is the second-to-last column
# Select the first 93 columns as features (X) and the second-to-last column as target (y)
X = df.iloc[:, :93]  # Features (first 93 columns)
y = df.iloc[:, -2]   # Target (second-to-last column)

# Split the data into training and testing sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features (optional but often improves model performance)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create a linear regression model (you can choose another model if you prefer)
model = LinearRegression()

# Train the model
model.fit(X_train_scaled, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test_scaled)

# Evaluate the model using R-squared
r2 = r2_score(y_test, y_pred)

# Print the R-squared value
print(f'R-squared: {r2:.4f}')
