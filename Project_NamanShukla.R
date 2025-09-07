library(tidyverse)
library(ggplot2)
library(dplyr)
library(DataExplorer)
library(corrplot)
 
df <- read.csv("C:\\Users\\naman\\Downloads\\application_data.csv\\application_data.csv")
 
dim(df)   
str(df)   
summary(df)   
 
# Missing Value Analysis
 
missing_vals <- sapply(df, function(x) sum(is.na(x)))
missing_df <- data.frame(Column = names(missing_vals), Missing = missing_vals)
missing_df <- missing_df %>% filter(Missing > 0) %>% arrange(desc(Missing))
 
 
# Target Variable Distribution 
table(df$TARGET)
prop.table(table(df$TARGET))   

ggplot(df, aes(x = as.factor(TARGET))) +
  geom_bar(fill = "skyblue") +
  labs(title = "Distribution of Target Variable", x = "Target (0 = No Default, 1 = Default)", y = "Count")

#Histogram
num_cols <- df %>% select(where(is.numeric))
hist_data <- num_cols[, 1:6]   
 
par(mfrow = c(2, 3))
for (col in names(hist_data)) {
  hist(hist_data[[col]], main = paste("Histogram of", col), col = "lightgreen", xlab = col)
}
 
 
# Correlation Matrix 
corr_data <- df %>% select(where(is.numeric)) %>% select(-SK_ID_CURR)
 
corr_data <- corr_data[, colSums(is.na(corr_data)) == 0]
 
cor_matrix <- cor(corr_data)
corrplot(cor_matrix, method = "color", type = "upper", tl.cex = 0.6, number.cex = 0.7)
 
cor_target <- cor_matrix[, "TARGET"]
cor_target_sorted <- sort(cor_target, decreasing = TRUE)
barplot(cor_target_sorted[2:15], horiz = TRUE, las = 2,
        main = "Top Features Positively Correlated with TARGET", col = "steelblue")
 
df %>% count(CODE_GENDER) %>%
  ggplot(aes(x = CODE_GENDER, y = n, fill = CODE_GENDER)) +
  geom_col() +
  labs(title = "Gender Distribution", y = "Count", x = "Gender") +
  theme_minimal()

df %>% count(NAME_CONTRACT_TYPE) %>%
  ggplot(aes(x = NAME_CONTRACT_TYPE, y = n, fill = NAME_CONTRACT_TYPE)) +
  geom_col() +
  labs(title = "Contract Type Distribution", y = "Count", x = "Contract Type") +
  theme_minimal()






#Handling missing values 
missing_perc <- sapply(df, function(x) mean(is.na(x)) * 100)
missing_perc <- sort(missing_perc[missing_perc > 0], decreasing = TRUE)
 
head(missing_perc, 10)

df_clean <- df[, which(missing_perc < 40)]
 
numeric_cols <- sapply(df_clean, is.numeric)
df_clean[numeric_cols] <- lapply(df_clean[numeric_cols], function(x) {
  x[is.na(x)] <- median(x, na.rm = TRUE)
  x
})
 
cat_cols <- sapply(df_clean, is.character)

get_mode <- function(x) {
  unique_vals <- unique(x[!is.na(x)])
  unique_vals[which.max(tabulate(match(x, unique_vals)))]
}

df_clean[cat_cols] <- lapply(df_clean[cat_cols], function(x) {
  x[is.na(x)] <- get_mode(x)
  x
}) 
head(df_clean[cat_cols])
print(cat_cols)



#Detect and treat outliers 
outlier_count <- function(x) {
  q1 <- quantile(x, 0.25)
  q3 <- quantile(x, 0.75)
  iqr <- q3 - q1
  sum(x < (q1 - 1.5 * iqr) | x > (q3 + 1.5 * iqr))
}

outlier_counts <- sapply(df_clean[numeric_cols], outlier_count)
sort(outlier_counts, decreasing = TRUE)[1:10]
  
 




#Encode Categorical Variable 
df_clean[cat_cols] <- lapply(df_clean[cat_cols], as.factor)
 
library(caret)

dummies_model <- dummyVars(" ~ .", data = df_clean, fullRank = TRUE)
df_ready <- data.frame(predict(dummies_model, newdata = df_clean)) 
str(df_ready)
sum(is.na(df_ready))   




#Filter Methods: Correlation matrix 
numeric_data <- df_ready %>% select(where(is.numeric))
 
cor_matrix <- cor(numeric_data)
cor_target <- abs(cor_matrix[, "TARGET"])
 
top_corr_features <- sort(cor_target, decreasing = TRUE)[2:11]
print(top_corr_features)

  
 



 
# Chi-Square Feature Selection (Categorical Features)
 
library(FSelector)
 
df_chi <- df_clean
 
df_chi$TARGET <- as.factor(df$TARGET)
 
char_cols <- sapply(df_chi, is.character)
df_chi[char_cols] <- lapply(df_chi[char_cols], as.factor)
 
factor_data <- df_chi %>% dplyr::select(where(is.factor))
 
if (!"TARGET" %in% colnames(factor_data)) {
  factor_data$TARGET <- df_chi$TARGET
}
 
chi_scores <- chi.squared(TARGET ~ ., data = factor_data)
 
chi_scores <- chi_scores[order(-chi_scores$attr_importance), ]
 
print("Top 10 Features by Chi-Square Importance:")
print(head(chi_scores, 10))

 
  
  
  
#Mutual Information 
 

  
library(FSelectorRcpp)
library(dplyr)
 
df_mi <- df_clean   
df_mi$TARGET <- as.factor(df$TARGET)   
 
df_mi <- df_mi %>%
  mutate(across(where(is.character), as.factor))
 
df_mi <- df_mi %>% select(where(is.factor))
 
df_mi <- df_mi %>% select(where(~ length(unique(.)) > 1))
 
df_mi <- df_mi %>% select(where(~ nlevels(.) < 50))
 
df_mi <- df_mi %>% relocate(TARGET, .after = last_col())
 
mi_scores <- information_gain(TARGET ~ ., data = df_mi)
 
mi_scores <- mi_scores %>% arrange(desc(importance))
 
print("Top 10 Features by Mutual Information:")
print(head(mi_scores, 10))






 

#Embedded methods: Lasso Feature Selection
library(glmnet)
library(caret)
library(dplyr)

# Function to safely run Lasso feature selection
run_lasso_feature_selection <- function(df_clean, target_vector) {
  # 1. Input validation
  if (missing(df_clean) || missing(target_vector)) {
    stop("Error: Both df_clean and target_vector must be provided")
  }
  
  if (nrow(df_clean) != length(target_vector)) {
    stop("Error: df_clean and target_vector have different lengths!")
  }
  
  # 2. Prepare the model dataframe
  df_model <- df_clean %>% 
    mutate(TARGET = target_vector) %>%
    mutate(across(where(is.character), as.factor))
  
  # Check for missing values
  missing_count <- sum(is.na(df_model))
  if (missing_count > 0) {
    warning(paste("Found", missing_count, "missing values. Removing rows with NA values."))
    df_model <- na.omit(df_model)
  }
  
  # Verify we have data after cleaning
  if (nrow(df_model) == 0) {
    stop("Error: No data remains after cleaning. Check for excessive missing values.")
  }
  
  # 3. Prepare response and predictors
  y <- as.numeric(df_model$TARGET) - 1  # Convert to 0/1 for binary classification
  x <- df_model %>% select(-TARGET) %>% as.data.frame()
  
  # 4. One-hot encode categorical variables
  tryCatch({
    # Check if we have factor variables that need encoding
    factor_vars <- sapply(x, is.factor)
    if (any(factor_vars)) {
      cat("One-hot encoding", sum(factor_vars), "categorical variables...\n")
      dummies <- dummyVars(~ ., data = x, fullRank = TRUE)
      x_matrix <- predict(dummies, x)
    } else {
      x_matrix <- as.matrix(x)
    }
    
    # Verify matrix dimensions
    cat("Created matrix with dimensions:", nrow(x_matrix), "rows x", ncol(x_matrix), "columns\n")
  }, error = function(e) {
    stop("One-hot encoding failed: ", e$message)
  })
  
  # 5. Train Lasso model
  cat("Training Lasso model with cross-validation...\n")
  tryCatch({
    # Set seed for reproducibility
    set.seed(123)
    
    cv_lasso <- cv.glmnet(
      x = as.matrix(x_matrix), 
      y = y, 
      alpha = 1,           # Lasso
      family = "binomial", # Logistic regression
      type.measure = "auc", # Use AUC for classification
      nfolds = min(10, nrow(x_matrix)), # Use 10-fold CV or fewer if limited data
      standardize = TRUE    # Standardize predictors
    )
    
    # Create diagnostic plot
    plot(cv_lasso)
    title("Cross-Validation Results for Lasso Model")
    
  }, error = function(e) {
    stop("Lasso model training failed: ", e$message)
  })
  
  # 6. Extract & summarize selected features
  tryCatch({
    # Get coefficients at the optimal lambda value
    coef_matrix <- coef(cv_lasso, s = "lambda.1se")
    nonzero_indices <- which(coef_matrix != 0)
    
    # Filter out intercept
    nonzero_indices <- nonzero_indices[rownames(coef_matrix)[nonzero_indices] != "(Intercept)"]
    
    # Get the feature names and coefficients
    if (length(nonzero_indices) > 0) {
      selected_features <- rownames(coef_matrix)[nonzero_indices]
      coef_values <- coef_matrix[nonzero_indices, 1]
      
      # Create results dataframe
      results <- data.frame(
        Feature = selected_features,
        Coefficient = coef_values,
        Importance = abs(coef_values)
      ) %>% arrange(desc(Importance))
      
      # Print results
      cat("\n✅ Lasso model complete!\n")
      cat("Optimal lambda (lambda.1se):", round(cv_lasso$lambda.1se, 6), "\n")
      cat("Number of selected features:", nrow(results), "out of", ncol(x_matrix), "\n\n")
      cat("Top selected features by importance:\n")
      print(results, row.names = FALSE)
      
      # Return results
      return(list(
        model = cv_lasso,
        selected_features = selected_features,
        results = results
      ))
    } else {
      cat("⚠️ No features were selected by the Lasso model at lambda.1se\n")
      cat("Consider trying a smaller lambda value or using lambda.min instead\n")
      
      # Try with lambda.min as alternative
      coef_matrix_min <- coef(cv_lasso, s = "lambda.min")
      nonzero_indices_min <- which(coef_matrix_min != 0)
      nonzero_indices_min <- nonzero_indices_min[rownames(coef_matrix_min)[nonzero_indices_min] != "(Intercept)"]
      
      if (length(nonzero_indices_min) > 0) {
        cat("With lambda.min, selected features:", length(nonzero_indices_min), "\n")
      }
      
      return(list(model = cv_lasso, selected_features = character(0)))
    }
  }, error = function(e) {
    stop("Feature extraction failed: ", e$message)
  })
}

# Example usage:
# result <- run_lasso_feature_selection(df_clean, df$TARGET)
















#RFE 
library(caret)
library(randomForest)
library(dplyr)
 
run_rfe_feature_selection <- function(df_clean, target_vector, 
                                      feature_sizes = c(5, 10, 15, 20),
                                      cv_folds = 5, 
                                      verbose = TRUE) {
   
  if (missing(df_clean) || missing(target_vector)) {
    stop("Error: Both df_clean and target_vector must be provided")
  }
  
  if (nrow(df_clean) != length(target_vector)) {
    stop("Error: df_clean and target_vector have different lengths!")
  }
   
  df_model <- df_clean
  df_model$TARGET <- target_vector
   
  df_model <- df_model %>%
    mutate(across(where(is.character), as.factor))
   
  missing_count <- sum(!complete.cases(df_model))
  if (missing_count > 0) {
    if (verbose) warning(paste("Found", missing_count, "rows with missing values. Removing these rows."))
    df_model <- df_model[complete.cases(df_model), ]
  }
   
  if (nrow(df_model) == 0) {
    stop("Error: No data remains after cleaning. Check for excessive missing values.")
  }
   
  y <- as.factor(df_model$TARGET)  # Target variable
   
  if (!"TARGET" %in% colnames(df_model)) {
    stop("Error: TARGET column not found in the dataframe")
  }
   
  predictor_data <- df_model %>% select(-TARGET)
   
  if (ncol(predictor_data) == 0) {
    stop("Error: No predictor columns available after removing TARGET")
  }
   
  tryCatch({ 
    factor_vars <- sapply(predictor_data, is.factor)
    
    if (any(factor_vars)) {
      if (verbose) cat("One-hot encoding", sum(factor_vars), "categorical variables...\n")
      dummies <- dummyVars(~ ., data = predictor_data, fullRank = TRUE)
      x <- as.data.frame(predict(dummies, newdata = predictor_data))
    } else {
      x <- predictor_data
    }
     
    if (verbose) cat("Final predictor matrix dimensions:", nrow(x), "rows x", ncol(x), "columns\n")
    stopifnot(nrow(x) == length(y))
    
  }, error = function(e) {
    stop("One-hot encoding failed: ", e$message)
  })
   
  max_features <- min(ncol(x), 50)   
   
  if (missing(feature_sizes)) {
    if (max_features <= 5) {
      feature_sizes <- c(1, max_features)
    } else if (max_features <= 20) {
      feature_sizes <- c(3, 5, 10, max_features)
    } else {
      step_size <- max(1, floor(max_features / 10))
      feature_sizes <- unique(c(5, 10, 15, seq(20, max_features, by = step_size)))
    }
  }
   
  feature_sizes <- feature_sizes[feature_sizes <= ncol(x)]
  feature_sizes <- sort(unique(feature_sizes))
  
  if (length(feature_sizes) == 0) {
    stop("Error: No valid feature sizes specified")
  }
  
  if (verbose) cat("Evaluating feature subsets of sizes:", paste(feature_sizes, collapse = ", "), "\n")
   
  if (verbose) cat("Starting RFE with Random Forest (", cv_folds, "-fold cross-validation)...\n")
  
  tryCatch({
 
    set.seed(123)
     
    control <- rfeControl(
      functions = rfFuncs,
      method = "cv",
      number = cv_folds,
      verbose = verbose
    )
     
    start_time <- Sys.time()
    
    rfe_model <- rfe(
      x = x,
      y = y,
      sizes = feature_sizes,
      rfeControl = control
    )
    
    end_time <- Sys.time()
    elapsed <- difftime(end_time, start_time, units = "mins")
    
    if (verbose) cat("RFE completed in", round(elapsed, 2), "minutes\n")
    
  }, error = function(e) {
    stop("RFE execution failed: ", e$message)
  })
   
  if (verbose) {
    cat("\n✅ Top features selected by RFE:", length(predictors(rfe_model)), "\n")
    print(predictors(rfe_model))
    
    cat("\n📈 RFE performance by feature count:\n")
 
    results_table <- rfe_model$results
    print(results_table)
     
    cat("\nGenerating performance plot...\n")
    plot(rfe_model, type = c("g", "o"))
  }
   
  return(list(
    model = rfe_model,
    selected_features = predictors(rfe_model),
    performance = rfe_model$results,
    optimal_n_features = rfe_model$optsize
  ))
}

 









#Visualization
 



 
selected_features_df <- data.frame(
  Feature = selected_features,
  Importance = rep(1, length(selected_features))
)

# Plot Lasso-selected features
library(ggplot2)
ggplot(selected_features_df, aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "orange") +
  coord_flip() +
  labs(title = "Features Selected by Lasso Regression",
       x = "Feature",
       y = "Selected (1 = Yes)") +
  theme_minimal()
