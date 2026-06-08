# Run this script from the project root (the folder containing the three
# DrivenData CSV files). In RStudio: Session > Set Working Directory > To
# Source File Location. Or uncomment and edit the line below.
# setwd("/path/to/pump-it-up-water-table")

library(ranger)
library(ggplot2)
library(corrplot)
library(caret)
library(tidyverse)
library(doParallel)
n_cores <- parallel::detectCores()

# Custom theme for consistent visualizations
viz_theme <- theme_minimal() + 
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    plot.title = element_text(face = "bold", size = 12)
  )

set.seed(42)

train_val <- read.csv("Pump_it_Up_Data_Mining_the_Water_Table_-_Training_set_values.csv",
                      stringsAsFactors = FALSE)
train_lab <- read.csv("Pump_it_Up_Data_Mining_the_Water_Table_-_Training_set_labels.csv",
                      stringsAsFactors = FALSE)
test_val  <- read.csv("Pump_it_Up_Data_Mining_the_Water_Table_-_Test_set_values.csv",
                      stringsAsFactors = FALSE)

test_ids <- test_val$id

# ==========================================================
#                 1) EDA (PRE-CLEANING)
# ==========================================================

# Target distribution
ggplot(train_lab, aes(x = status_group, fill = status_group)) +
  geom_bar() +
  geom_text(stat = 'count', aes(label = after_stat(count)), vjust = -0.5) +
  labs(title = "1. Target Distribution (status_group)", y = "Count") +
  viz_theme

# 2) NA rate per feature (pre-cleaning)  +  cardinality per categorical
missing_strings <- c("0", " 0", "0 ", "0.0", "unknown", "Unknown", "none", "None", "-")
miss_norm <- tolower(trimws(missing_strings))

raw_missing_rate <- sapply(train_val, function(col) {
  if (is.character(col)) {
    x <- tolower(trimws(col))
    mean(is.na(x) | x %in% miss_norm)
  } else {
    mean(is.na(col) | col == 0)
  }
})

na_df <- data.frame(
  feature = names(raw_missing_rate),
  missing_rate = as.numeric(raw_missing_rate)
) %>%
  filter(missing_rate > 0) %>%
  arrange(desc(missing_rate))

ggplot(na_df, aes(x = reorder(feature, missing_rate), y = missing_rate)) +
  geom_col(fill = "tomato") +
  coord_flip() +
  labs(title = "2. Missing/Zero Rates (Pre-cleaning)", 
       x = "Feature", y = "Missing Rate") +
  scale_y_continuous(labels = scales::percent) +
  viz_theme

# Cardinality per category
cat_cols <- names(train_val)[sapply(train_val, is.character)]
card_df <- data.frame(
  feature = cat_cols,
  n_levels = sapply(train_val[cat_cols], n_distinct)
) %>%
  arrange(desc(n_levels)) %>%
  slice(1:15)

ggplot(card_df, aes(x = reorder(feature, n_levels), y = n_levels)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(title = "3. Top 15 Feature Cardinalities (Pre-cleaning)", 
       x = "Feature", y = "# Unique Values") +
  viz_theme

# ==========================================================
#               2) Combine train + test
# ==========================================================

train <- left_join(train_val, train_lab, by = "id") %>% mutate(is_train = TRUE)
test  <- test_val %>% mutate(status_group = NA, is_train = FALSE)

all_data <- bind_rows(train, test)

# Remove target to prevent leakage during preprocessing (prevents "Unknown" leakage)
y <- all_data$status_group
all_data$status_group <- NULL

# ==========================================================
#               3) Cleaning (strings -> NA)
# ==========================================================

clean_char_na <- function(x) {
  x <- as.character(x)
  x_norm <- tolower(trimws(x))
  x[x_norm %in% miss_norm] <- NA
  x
}

all_data <- all_data %>%
  mutate(across(where(is.character), clean_char_na))

# ==========================================================
#               4) Date features
# ==========================================================

all_data$date_recorded <- ymd(all_data$date_recorded)
all_data$record_year <- year(all_data$date_recorded)
all_data$record_month <- month(all_data$date_recorded)

# ==========================================================
#               5) Pump age
# ==========================================================

all_data$construction_year[all_data$construction_year == 0] <- NA
all_data$age_imputed_flag <- ifelse(is.na(all_data$construction_year), 1, 0)

median_cy <- median(all_data$construction_year, na.rm = TRUE)
all_data$construction_year[is.na(all_data$construction_year)] <- median_cy

all_data$pump_age <- all_data$record_year - all_data$construction_year
all_data$pump_age[all_data$pump_age < 0 | is.na(all_data$pump_age)] <-
  median(all_data$pump_age, na.rm = TRUE)

# ==========================================================
#               6) GPS / geo cleaning
# ==========================================================

all_data$missing_height <- ifelse(all_data$gps_height == 0, 1, 0)

all_data <- all_data %>%
  mutate(
    loc_invalid = (longitude < 10 | abs(latitude) < 0.001),
    longitude = if_else(loc_invalid, NA, longitude),
    latitude = if_else(loc_invalid, NA, latitude)
  ) %>%
  mutate(
    longitude = coalesce(longitude, median(longitude[is_train & !is.na(longitude)], na.rm = TRUE)),
    latitude  = coalesce(latitude, median(latitude[is_train & !is.na(latitude)], na.rm = TRUE))
  )

# ==========================================================
#               7) Take log
# ==========================================================

all_data$amount_log <- log1p(all_data$amount_tsh)
all_data$pop_log <- log1p(all_data$population)

# ==========================================================
#               8) Lumping high-cardinality cats
# ==========================================================

lump_n <- function(x, n) fct_lump_n(as_factor(x), n = n, other_level = "Other")

all_data$funder <- lump_n(all_data$funder, 20)
all_data$installer <- lump_n(all_data$installer, 20)
all_data$scheme_name <- lump_n(all_data$scheme_name, 20)
all_data$ward <- lump_n(all_data$ward, 40)
all_data$subvillage <- lump_n(all_data$subvillage, 40)

# Convert remaining chars tofactor, explicit NA -> "Unknown"
all_data <- all_data %>%
  mutate(across(where(is.character), as_factor)) %>%
  mutate(across(where(is.factor), ~ fct_explicit_na(., na_level = "Unknown")))

# ==========================================================
#               9) Drop columns
# ==========================================================

drop_cols <- c(
  "id",
  "date_recorded",
  "num_private",
  "recorded_by",
  "wpt_name",
  "amount_tsh",
  "population",
  "construction_year",
  "record_year",
  "extraction_type_group", "extraction_type_class",
  "management_group",
  "payment_type",
  "quantity_group",
  "source_type", "source_class",
  "waterpoint_type_group",
  "scheme_management"
)

all_data <- all_data[, !(names(all_data) %in% drop_cols)]

# Put target back unchanged + split
all_data$status_group <- y

df_train <- all_data %>% filter(is_train) %>% select(-is_train)
df_test <- all_data %>% filter(!is_train) %>% select(-is_train, -status_group)

df_train$status_group <- factor(df_train$status_group)

# ==========================================================
#                 EDA (POST-CLEANING)
# ==========================================================

# 3) Pump age vs status (boxplot)
ggplot(df_train, aes(x = status_group, y = pump_age, fill = status_group)) +
  geom_boxplot(alpha = 0.7) +
  labs(title = "4. Pump Age vs Status", y = "Pump Age (years)") +
  viz_theme

# 4) Region vs status (stacked proportion) - top 15 regions for readability
df_train_region <- df_train %>%
  mutate(region_plot = fct_lump_n(region, 15, other_level = "Other"))

ggplot(df_train_region, aes(x = region_plot, fill = status_group)) +
  geom_bar(position = "fill") +
  coord_flip() +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "5. Region vs Status (Proportions, Top 15)", 
       x = "Region", y = "Proportion") +
  viz_theme

# 5) Quantity vs status
ggplot(df_train, aes(x = quantity, fill = status_group)) +
  geom_bar(position = "fill") +
  coord_flip() +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "6. Quantity vs Status", y = "Proportion") +
  viz_theme

# 6) Waterpoint type vs status (top 15)
df_train_wpt <- df_train %>%
  mutate(wpt_plot = fct_lump_n(waterpoint_type, 15, other_level = "Other"))

ggplot(df_train_wpt, aes(x = wpt_plot, fill = status_group)) +
  geom_bar(position = "fill") +
  coord_flip() +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "7. Waterpoint Type vs Status (Top 15)", y = "Proportion") +
  viz_theme

# 7) Payment vs status
ggplot(df_train, aes(x = payment, fill = status_group)) +
  geom_bar(position = "fill") +
  coord_flip() +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "8. Payment vs Status", y = "Proportion") +
  viz_theme

# 8) Correlation matrix (numeric only)
num_df <- df_train %>% select(where(is.numeric))
if (ncol(num_df) > 2) {
  v <- sapply(num_df, var, na.rm = TRUE)
  keep <- names(sort(v, decreasing = TRUE))[1:min(25, length(v))]
  cor_mat <- cor(num_df[, keep], use = "pairwise.complete.obs")
  corrplot(cor_mat, method = "color", type = "upper", tl.cex = 0.7, 
           title = "9. Correlation Matrix (Top 25 by Variance)", mar = c(0,0,1,0), 
           addCoef.col = "black", number.cex = 0.6)
}

# 9) Numeric distributions: amount_log & pop_log by status
ggplot(df_train, aes(x = amount_log, fill = status_group)) +
  geom_density(alpha = 0.5) +
  labs(title = "10a. Amount (Log) Distribution by Status") +
  viz_theme

ggplot(df_train, aes(x = pop_log, fill = status_group)) +
  geom_density(alpha = 0.5) +
  labs(title = "10b. Population (Log) Distribution by Status") +
  viz_theme

# ==========================================================
# 10) Hyperparameter tuning
# ==========================================================

k <- 5
folds <- createFolds(df_train$status_group, k = k, list = TRUE)

candidates <- expand.grid(
  mtry = c(4,5,6,8,10,12),
  min.node.size = c(1,3,5),
  splitrule = "gini",
  stringsAsFactors = FALSE
)

tuning_results <- candidates
tuning_results$cv_acc <- NA_real_

best_score <- -Inf
best <- NULL

for (i in seq_len(nrow(candidates))) {
  cfg <- candidates[i, ]
  cat(sprintf("CV %d/%d: mtry=%d, min.node=%d\n",
              i, nrow(candidates), cfg$mtry, cfg$min.node.size))
  
  tuning_results$cv_acc[i] <- mean(sapply(folds, function(idx_val) {
    tr <- df_train[-idx_val, ]
    va <- df_train[idx_val, ]
    
    m <- ranger(
      status_group ~ .,
      data = tr,
      num.trees = 600,
      mtry = cfg$mtry,
      min.node.size = cfg$min.node.size,
      splitrule = cfg$splitrule,
      respect.unordered.factors = "order",
      seed = 42,
      num.threads = n_cores
    )
    
    p <- predict(m, data = va)$predictions
    mean(p == va$status_group)
  }))
  
  if (tuning_results$cv_acc[i] > best_score) {
    best_score <- tuning_results$cv_acc[i]
    best <- cfg
  }
}

cat("Best CV accuracy:", best_score, "\n")
print(best)

# Visualize tuning results
ggplot(tuning_results, 
                   aes(x = factor(mtry), y = cv_acc, 
                       color = factor(min.node.size), group = min.node.size)) +
  geom_point(size = 3) +
  geom_line() +
  facet_wrap(~ splitrule) +
  labs(title = "11. Cross-Validation Hyperparameter Tuning Results",
       x = "mtry", y = "Mean CV Accuracy", color = "Min Node Size") +
  viz_theme

# ==========================================================
#               11) Train final + model plots
# ==========================================================

final_model <- ranger(
  status_group ~ .,
  data = df_train,
  num.trees = 2000,
  mtry = best$mtry,
  min.node.size = best$min.node.size,
  splitrule = best$splitrule,
  respect.unordered.factors = "order",
  importance = "impurity",
  seed = 42,
  num.threads = n_cores
)

# 10) Feature importance (bar chart, top 30)
imp <- sort(final_model$variable.importance, decreasing = TRUE)
imp_df <- data.frame(
  feature = names(imp),
  importance = as.numeric(imp)
) %>% slice(1:30)

ggplot(imp_df, aes(x = reorder(feature, importance), y = importance)) +
  geom_col(fill = "darkgreen") +
  coord_flip() +
  labs(title = "12. Top 25 Feature Importances", 
       x = "Feature", y = "Impurity Importance") +
  viz_theme

# 11) Confusion matrix heatmap (OOB)
oob_pred <- final_model$predictions
conf_mat <- table(True = df_train$status_group, Pred = oob_pred)
conf_df <- as.data.frame(conf_mat)

ggplot(conf_df, aes(x = Pred, y = True, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), size = 4, color = "white", fontface = "bold") +
  scale_fill_gradient(low = "lightblue", high = "darkblue") +
  labs(title = "13. Confusion Matrix Heatmap (OOB)", 
       x = "Predicted", y = "True") +
  viz_theme +
  theme(legend.position = "right")

cat("OOB accuracy (final_model):", mean(oob_pred == df_train$status_group), "\n")

# ==========================================================
#               12) Predict test + submission
# ==========================================================

pred_test <- predict(final_model, data = df_test)$predictions

submission <- data.frame(
  id = test_ids,
  status_group = pred_test
)

write.csv(submission, "submission_final.csv", row.names = FALSE)
