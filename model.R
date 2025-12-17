# Install necessary packages
install.packages("ggplot2")
install.packages("dplyr")
install.packages("randomForest")
install.packages("caret")

# Load libraries
library(ggplot2)
library(dplyr)
library(randomForest)
library(caret)

# Load dataset
setwd("F:/Murdoch University/INFORMATION TECHNOLOGY/ICT583/FinalAssignment.ICT583/Assignment2_ICT583/")

# Load the dataset
data = read.csv('ICT583 s2 2024 dataset.csv',sep = ",", header=TRUE)

# Inspect the first few rows of the dataset
head(data)

# Check the structure of the dataset
str(data)




#Data Pre-processing

# Remove rows with missing values
data <- na.omit(data)

# Check if there are any remaining missing values
sum(is.na(data))  # Should return 0 if all missing data is removed

# Convert categorical variables to factors
data$MMSE_class <- as.factor(data$MMSE_class)
data$Education_ID <- as.factor(data$Education_ID)
data$Mobility <- as.factor(data$Mobility)
data$Hyperlipidaemia <- as.factor(data$Hyperlipidaemia)
data$MNAa_q3 <- as.factor(data$MNAa_q3)

# Confirm structure to check factor conversion
str(data)

#Exploratory Data Analysis (EDA)
# Summary statistics of continuous variables
summary(data[, c("Age", "BMI", "body_height", "body_weight", "waist", "MNAa_tot", "MNAb_tot")])

#Visualization

# Load the ggplot2 library for visualization
library(ggplot2)

# Histogram for Age
ggplot(data, aes(x = Age)) +
  geom_histogram(binwidth = 5, fill = "skyblue", color = "black") +
  labs(title = "Distribution of Age", x = "Age", y = "Frequency") +
  theme_minimal()

# Histogram for BMI
ggplot(data, aes(x = BMI)) +
  geom_histogram(binwidth = 1, fill = "orange", color = "black") +
  labs(title = "Distribution of BMI", x = "BMI", y = "Frequency") +
  theme_minimal()


# Scatter plot for Age vs BMI, colored by MMSE_class (Dementia Risk)
ggplot(data, aes(x = Age, y = BMI, color = factor(MMSE_class))) +
  geom_point() +
  labs(title = "Age vs BMI by Dementia Risk", x = "Age", y = "BMI")

# Scatter plot for Age vs body_height, colored by MMSE_class (Dementia Risk)
ggplot(data, aes(x = Age, y = body_height, color = factor(MMSE_class))) +
  geom_point() +
  labs(title = "Age vs body_height by Dementia Risk", x = "Age", y = "body_height")

# Scatter plot for Age vs body_height, colored by MMSE_class (Dementia Risk)
ggplot(data, aes(x = BMI, y = body_height, color = factor(MMSE_class))) +
  geom_point() +
  labs(title = "Age vs body_height by Dementia Risk", x = "Age", y = "body_height")

# Scatter plot for Age vs waist, colored by MMSE_class (Dementia Risk)
ggplot(data, aes(x = Age, y = waist, color = factor(MMSE_class))) +
  geom_point() +
  labs(title = "Age vs waist by Dementia Risk", x = "Age", y = "waist")

# Scatter plot for Age vs waist, colored by MMSE_class (Dementia Risk)
ggplot(data, aes(x = BMI, y = waist, color = factor(MMSE_class))) +
  geom_point() +
  labs(title = "Age vs waist by Dementia Risk", x = "Age", y = "waist")

# Scatter plot for Age vs MNAa_tot, colored by MMSE_class (Dementia Risk)
ggplot(data, aes(x = Age, y = MNAa_tot, color = factor(MMSE_class))) +
  geom_point() +
  labs(title = "Age vs MNAa_tot by Dementia Risk", x = "Age", y = "MNAa_tot")

# Scatter plot for BMI vs MNAb_tot, colored by MMSE_class (Dementia Risk)
ggplot(data, aes(x = BMI, y = MNAb_tot, color = factor(MMSE_class))) +
  geom_point() +
  labs(title = "BMI vs MNAb_tot by Dementia Risk", x = "Age", y = "MNAb_tot")


# Bar plot to show dementia risk by Education_ID status
ggplot(data, aes(x = Education_ID, fill = factor(MMSE_class))) +
  geom_bar(position = "dodge") +
  labs(title = "Dementia Risk by Education_ID Status", x = "Education_ID Status", y = "Count")

# Bar plot to show dementia risk by Mobility status
ggplot(data, aes(x = Mobility, fill = factor(MMSE_class))) +
  geom_bar(position = "dodge") +
  labs(title = "Dementia Risk by Mobility Status", x = "Mobility Status", y = "Count")

# Bar plot to show dementia risk by Hyperlipidaemia status
ggplot(data, aes(x = Hyperlipidaemia, fill = factor(MMSE_class))) +
  geom_bar(position = "dodge") +
  labs(title = "Dementia Risk by Hyperlipidaemia Status", x = "Hyperlipidaemia Status", y = "Count")

# Bar plot to show dementia risk by MNAa_q3 status
ggplot(data, aes(x = MNAa_q3, fill = factor(MMSE_class))) +
  geom_bar(position = "dodge") +
  labs(title = "Dementia Risk by MNAa_q3 Status", x = "MNAa_q3 Status", y = "Count")

#Split Data into Training and Testing Sets

# Set seed for reproducibility
set.seed(123)

# Split the data into training (80%) and testing (20%)
train_index <- createDataPartition(data$MMSE_class, p = 0.8, list = FALSE)
train_data <- data[train_index, ]
test_data <- data[-train_index, ]

# Check the dimensions of the training and testing sets
dim(train_data)
dim(test_data)

#Scale Continuous Variables for Logistic Regression

# Scale continuous variables in the training set (Logistic Regression requires scaling)
train_data_scaled <- train_data

# Calculate mean and standard deviation of each continuous variable in the training data
train_means <- apply(train_data[, c("Age", "BMI", "MNAa_tot", "MNAb_tot")], 2, mean)
train_sds <- apply(train_data[, c("Age", "BMI", "MNAa_tot", "MNAb_tot")], 2, sd)

# Scale the continuous variables in the training data by subtracting the mean and dividing by the standard deviation
train_data_scaled[, c("Age", "BMI", "MNAa_tot", "MNAb_tot")] <- scale(train_data[, c("Age", "BMI", "MNAa_tot", "MNAb_tot")], 
                                                                                                             center = train_means, scale = train_sds)
# Check the summary statistics to ensure variables are scaled properly
summary(train_data_scaled[, c("Age", "BMI", "MNAa_tot", "MNAb_tot")])

# Look at the first few rows to see the scaled data
head(train_data_scaled[, c("Age", "BMI", "MNAa_tot", "MNAb_tot")])
# Check if there are any missing values after scaling
anyNA(train_data_scaled)  # This should return FALSE if no missing values

# Scale the continuous variables in the test data using mean and standard deviation of the training data
test_data_scaled <- test_data
test_data_scaled[, c("Age", "BMI", "MNAa_tot", "MNAb_tot")] <- scale(test_data[, c("Age", "BMI", "MNAa_tot", "MNAb_tot")], center = train_means, scale = train_sds)

# Build the Logistic Regression

# Build the Logistic Regression model using the scaled training data
log_model <- glm(MMSE_class ~ Age + BMI + MNAa_tot + MNAb_tot + Education_ID, 
                 data = train_data_scaled, 
                 family = binomial)
# Display the summary of the Logistic Regression model to see the significance of each variable
summary(log_model)

#Build Random Forest Model

# Load the randomForest library (if it's not already loaded)
library(randomForest)
# Build the Random Forest model using the training data
rf_model <- randomForest(MMSE_class ~ Age + BMI +  waist + Education_ID + MNAa_tot + MNAb_tot  + Mobility + MNAa_q3 , 
                         data = train_data, 
                         ntree = 100)  # ntree = 100 specifies that the model should use 100 decision trees

# View the details of Random Forest model
print(rf_model)

# Model Evaluation on Testing Data (LOGISTIC REGRESSION)

# Predict dementia risk on the test data using the Logistic Regression model
log_pred <- predict(log_model, test_data_scaled, type = "response")
# Convert the predicted probabilities into binary outcomes (0 or 1) based on a threshold of 0.5
log_pred_binary <- ifelse(log_pred > 0.5, 1, 0)
# Evaluate the Logistic Regression model’s performance using a confusion matrix
confusionMatrix(factor(log_pred_binary), factor(test_data_scaled$MMSE_class))

#Model Evaluation on Testing Data (RANDOM FOREST)

# Predict dementia risk on the test data using the Random Forest model
rf_pred <- predict(rf_model, test_data)
# Evaluate the Random Forest model’s performance using a confusion matrix
confusionMatrix(rf_pred, test_data$MMSE_class)
#RESULT

# Calculate accuracy of the Logistic Regression model on the test data
log_accuracy <- mean(log_pred_binary == test_data_scaled$MMSE_class)
print(paste("Logistic Regression Accuracy on Test Data:", round(log_accuracy * 100, 2), "%"))

# Calculate accuracy of the Random Forest model on the test data
rf_accuracy <- mean(rf_pred == test_data$MMSE_class)
print(paste("Random Forest Accuracy on Test Data:", round(rf_accuracy * 100, 2), "%"))

# Compare and Print the Better Model
if (log_accuracy > rf_accuracy) {
  print("Logistic Regression has higher accuracy on the test data.")
} else if (rf_accuracy > log_accuracy) {
  print("Random Forest has higher accuracy on the test data.")
} else {
  print("Both models have the same accuracy on the test data.")
}



