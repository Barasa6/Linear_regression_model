import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
data = pd.read_csv("road_accidents.csv")

X = data[['Vehicle_Speed', 'Weather_Condition', 'Road_Surface','Light_Condition', 'Number_of_Vehicles', 'Driver_Age']]

# Create a Dependent variable & Split data into train and test sets
y = data['Accident_Severity']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save the model for future use
joblib.dump(model, 'accident_severity_model.pkl')

# Hypothetical situation
example = pd.DataFrame({
    'Vehicle_Speed': [80],
    'Weather_Condition': [2],    
    'Road_Surface': [1],        
    'Light_Condition': [1],      
    'Number_of_Vehicles': [2],
    'Driver_Age': [30]
})

prediction = model.predict(example)
print("Predicted Accident Severity:", prediction[0])
