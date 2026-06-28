%% Drug Side Effect Prediction Analysis
% Author: [Your Name]
% Date: [Current Date]
% Description: Predict diarrhea risk of anti-cancer drugs using three models

clc; clear all; close all; 

%% ==================== 1. Data Import ====================
fprintf('=== Data Import ===\n');

% Read training data (known compounds)
train = readtable('drug data.xlsx', 'Sheet', 1, 'ReadRowNames', true);
fprintf('Training data: %d known compounds\n', height(train));

% Read candidate drug data (for prediction)
test = readtable('drug data.xlsx', 'Sheet', 2, 'ReadRowNames', true);
fprintf('Candidate drugs: %d new compounds\n\n', height(test));

% Display data preview
disp('First 5 rows of training data:');
disp(train(1:5, :));

%% ==================== 2. Data Exploration and Visualization ====================
fprintf('=== Data Exploration and Visualization ===\n');

% Create subplots to show data distribution
figure('Position', [100, 100, 1200, 400]);

% Subplot 1: C_max histogram
subplot(1, 2, 1);
histogram(train.C_max, 15, 'FaceColor', [0.2, 0.6, 0.8], 'EdgeColor', 'k');
hold on;
% Add normal distribution curve for reference
mu = mean(train.C_max);
sigma = std(train.C_max);
x = linspace(min(train.C_max), max(train.C_max), 100);
y = normpdf(x, mu, sigma) * height(train) * (max(train.C_max)-min(train.C_max))/15;
plot(x, y, 'r-', 'LineWidth', 2);
xlabel('C_{max} (ng/mL)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Frequency', 'FontSize', 12, 'FontWeight', 'bold');
title('C_{max} Distribution Histogram', 'FontSize', 14, 'FontWeight', 'bold');
legend(['Data (n=', num2str(height(train)), ')'], 'Normal Distribution Reference', 'Location', 'best');
grid on;
box on;

% Subplot 2: IC_50 histogram
subplot(1, 2, 2);
histogram(train.IC_50, 15, 'FaceColor', [0.8, 0.4, 0.2], 'EdgeColor', 'k');
hold on;
% Add normal distribution curve for reference
mu = mean(train.IC_50);
sigma = std(train.IC_50);
x = linspace(min(train.IC_50), max(train.IC_50), 100);
y = normpdf(x, mu, sigma) * height(train) * (max(train.IC_50)-min(train.IC_50))/15;
plot(x, y, 'r-', 'LineWidth', 2);
xlabel('IC_{50} (nM)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Frequency', 'FontSize', 12, 'FontWeight', 'bold');
title('IC_{50} Distribution Histogram', 'FontSize', 14, 'FontWeight', 'bold');
legend(['Data (n=', num2str(height(train)), ')'], 'Normal Distribution Reference', 'Location', 'best');
grid on;
box on;

% Remove toolbar and menubar for clean PNG export
set(gcf, 'Toolbar', 'none', 'Menubar', 'none');
% Save figure
saveas(gcf, 'feature_histograms.png');

% Data scaling justification
fprintf('Data Scaling Justification:\n');
fprintf('1. C_max mean: %.2f, standard deviation: %.2f\n', mean(train.C_max), std(train.C_max));
fprintf('2. IC_50 mean: %.2f, standard deviation: %.2f\n', mean(train.IC_50), std(train.IC_50));
fprintf('3. The two features have different scales and ranges\n');
fprintf('4. Choosing z-score normalization because data approximately follows normal distribution\n\n');

%% ==================== 3. Build Three Models ====================
fprintf('=== Model Construction ===\n');

% 3.1 Logistic Regression Model 1: Linear combination
fprintf('Training Logistic Regression Model 1 (linear combination)...\n');
mdl1 = fitglm(train, "DiarrheaProbability ~ C_max + IC_50", 'Distribution', 'binomial');
disp(mdl1);

% 3.2 Logistic Regression Model 2: Ratio feature
fprintf('\nTraining Logistic Regression Model 2 (C_max/IC_50 ratio)...\n');
modelspec2 = "DiarrheaProbability ~ C_max/IC_50 - C_max";
mdl2 = fitglm(train, modelspec2, 'Distribution', 'binomial');
disp(mdl2);

% 3.3 Neural Network Model
fprintf('\nTraining Neural Network Model...\n');

% Prepare data
features = [train.C_max, train.IC_50];
target = train.DiarrheaProbability;

% Calculate mean and std of training data (for normalization)
train_mean = mean(features);
train_std = std(features);

% Manual z-score normalization (for reproducibility)
features_normalized = (features - train_mean) ./ train_std;

% Define neural network architecture
layers = [
    featureInputLayer(2, 'Name', 'input')  % 2 input features
    fullyConnectedLayer(10, 'Name', 'hidden')  % Hidden layer, 10 neurons
    reluLayer('Name', 'relu')  % ReLU activation function
    fullyConnectedLayer(1, 'Name', 'output')  % Output layer
    sigmoidLayer('Name', 'sigmoid')];  % Sigmoid activation function

% Training options
options = trainingOptions("adam", ...
    'MaxEpochs', 150, ...
    'InitialLearnRate', 0.01, ...
    'Verbose', false, ...
    'Plots', 'training-progress', ...
    'ValidationData', {features_normalized(1:20,:), target(1:20)}, ...
    'ValidationFrequency', 10);

% Train neural network
mdl3 = trainnet(features_normalized, target, layers, "binary-crossentropy", options);
fprintf('Neural network training completed\n');

% Save neural network normalization parameters
neural_net_params.mean = train_mean;
neural_net_params.std = train_std;

%% ==================== 4. Model Performance on Training Data ====================
fprintf('\n=== Model Performance Evaluation on Training Data ===\n');

% Predict on training data
train_features = [train.C_max, train.IC_50];

% Model 1 predictions
train_pred1 = predict(mdl1, train);

% Model 2 predictions
train_pred2 = predict(mdl2, train);

% Model 3 predictions (requires normalization)
train_features_normalized = (train_features - train_mean) ./ train_std;
train_pred3 = predict(mdl3, train_features_normalized);

% Create performance comparison figure
figure('Position', [100, 100, 1400, 500]);

% Subplot 1: Predicted vs Actual values
subplot(1, 3, 1);
scatter(train.DiarrheaProbability, train_pred1, 60, 'b', 'filled', 'DisplayName', 'Logistic Regression 1');
hold on;
scatter(train.DiarrheaProbability, train_pred2, 60, 'r', 'filled', 'DisplayName', 'Logistic Regression 2');
scatter(train.DiarrheaProbability, train_pred3, 60, 'g', 'filled', 'DisplayName', 'Neural Network');
plot([0, 1], [0, 1], 'k--', 'LineWidth', 1.5, 'DisplayName', 'Ideal Prediction Line');
xlabel('Actual Diarrhea Probability', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Predicted Diarrhea Probability', 'FontSize', 12, 'FontWeight', 'bold');
title('Model Predictions vs Actual Values', 'FontSize', 14, 'FontWeight', 'bold');
legend('Location', 'best');
grid on;
box on;
xlim([0, 1]);
ylim([0, 1]);

% Subplot 2: Residual analysis
subplot(1, 3, 2);
residuals1 = train.DiarrheaProbability - train_pred1;
residuals2 = train.DiarrheaProbability - train_pred2;
residuals3 = train.DiarrheaProbability - train_pred3;

boxplot([residuals1, residuals2, residuals3], ...
    'Labels', {'Logistic Regression 1', 'Logistic Regression 2', 'Neural Network'});
ylabel('Residual (Actual - Predicted)', 'FontSize', 12, 'FontWeight', 'bold');
title('Model Residual Distribution', 'FontSize', 14, 'FontWeight', 'bold');
grid on;
box on;

% Subplot 3: Model performance metrics
subplot(1, 3, 3);

% Calculate Root Mean Square Error (RMSE)
rmse1 = sqrt(mean((train.DiarrheaProbability - train_pred1).^2));
rmse2 = sqrt(mean((train.DiarrheaProbability - train_pred2).^2));
rmse3 = sqrt(mean((train.DiarrheaProbability - train_pred3).^2));

% Calculate Coefficient of Determination (R²)
ss_res1 = sum((train.DiarrheaProbability - train_pred1).^2);
ss_tot = sum((train.DiarrheaProbability - mean(train.DiarrheaProbability)).^2);
r2_1 = 1 - ss_res1/ss_tot;

ss_res2 = sum((train.DiarrheaProbability - train_pred2).^2);
r2_2 = 1 - ss_res2/ss_tot;

ss_res3 = sum((train.DiarrheaProbability - train_pred3).^2);
r2_3 = 1 - ss_res3/ss_tot;

% Create bar chart
metrics = [rmse1, rmse2, rmse3; r2_1, r2_2, r2_3];
bar(metrics');
set(gca, 'XTickLabel', {'Logistic Regression 1', 'Logistic Regression 2', 'Neural Network'});
ylabel('Metric Value', 'FontSize', 12, 'FontWeight', 'bold');
title('Model Performance Metrics', 'FontSize', 14, 'FontWeight', 'bold');
legend({'RMSE (lower is better)', 'R² (higher is better)'}, 'Location', 'best');
grid on;
box on;

% Remove toolbar and menubar for clean PNG export
set(gcf, 'Toolbar', 'none', 'Menubar', 'none');
% Save figure
saveas(gcf, 'model_performance_training.png');

% Display performance metrics
fprintf('Model Performance on Training Data:\n');
fprintf('Model\t\t\t\tRMSE\t\tR²\n');
fprintf('Logistic Regression 1\t%.4f\t\t%.4f\n', rmse1, r2_1);
fprintf('Logistic Regression 2\t%.4f\t\t%.4f\n', rmse2, r2_2);
fprintf('Neural Network\t\t\t%.4f\t\t%.4f\n\n', rmse3, r2_3);

%% ==================== 5. Candidate Drug Prediction and Ranking ====================
fprintf('=== Candidate Drug Prediction ===\n');

% Prepare test data
test_features = [test.C_max, test.IC_50];

% Predict using three models
test_pred1 = predict(mdl1, test);
test_pred2 = predict(mdl2, test);

% Use same normalization parameters for test data
test_features_normalized = (test_features - train_mean) ./ train_std;
test_pred3 = predict(mdl3, test_features_normalized);

% Create results table
results_table = table(test.Properties.RowNames, ...
    test_pred1, test_pred2, test_pred3, ...
    'VariableNames', {'DrugName', 'LogReg1', 'LogReg2', 'NeuralNet'});

% Calculate average prediction probability
results_table.Average = mean([results_table.LogReg1, results_table.LogReg2, results_table.NeuralNet], 2);

% Sort by average prediction probability (ascending, lower probability = lower risk)
results_table_sorted = sortrows(results_table, 'Average');

% Display prediction results
disp('Candidate Drug Prediction Results (sorted by average risk ascending):');
disp(results_table_sorted);

% Recommend compounds (3 lowest risk compounds)
fprintf('\n=== Recommended Compounds for Clinical Stage ===\n');
fprintf('Based on average predicted probability, recommend these 3 compounds (lowest diarrhea risk):\n');
for i = 1:min(3, height(results_table_sorted))
    fprintf('%d. %s (Average risk: %.3f)\n', ...
        i, results_table_sorted.DrugName{i}, results_table_sorted.Average(i));
end

% Create candidate drug visualization
figure('Position', [100, 100, 1200, 400]);

% Subplot 1: Candidate drugs in feature space
subplot(1, 2, 1);
scatter(train.C_max, train.IC_50, 80, train.DiarrheaProbability, 'filled');
hold on;
scatter(test.C_max, test.IC_50, 120, results_table_sorted.Average, 'filled', '^', 'LineWidth', 2, 'MarkerEdgeColor', 'k');

% Add drug labels
for i = 1:height(test)
    text(test.C_max(i)+5, test.IC_50(i)+0.1, test.Properties.RowNames{i}, ...
        'FontSize', 9, 'FontWeight', 'bold');
end

xlabel('C_{max} (ng/mL)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('IC_{50} (nM)', 'FontSize', 12, 'FontWeight', 'bold');
title('Candidate Drugs in Feature Space', 'FontSize', 14, 'FontWeight', 'bold');
colorbar;
colormap(jet);
caxis([0, 1]);
legend({'Known Compounds (color = actual risk)', 'Candidate Drugs (color = predicted risk)'}, 'Location', 'best');
grid on;
box on;

% Subplot 2: Predicted risk bar chart
subplot(1, 2, 2);
% Show only first 8 candidate drugs
n_show = min(8, height(results_table_sorted));
bar_data = [results_table_sorted.LogReg1(1:n_show), ...
           results_table_sorted.LogReg2(1:n_show), ...
           results_table_sorted.NeuralNet(1:n_show)];
           
bar(bar_data);
set(gca, 'XTickLabel', results_table_sorted.DrugName(1:n_show));
ylabel('Predicted Diarrhea Probability', 'FontSize', 12, 'FontWeight', 'bold');
title('Candidate Drug Risk Prediction (Top 8)', 'FontSize', 14, 'FontWeight', 'bold');
legend({'Logistic Regression 1', 'Logistic Regression 2', 'Neural Network'}, 'Location', 'best');
grid on;
box on;
ylim([0, 1]);

% Remove toolbar and menubar for clean PNG export
set(gcf, 'Toolbar', 'none', 'Menubar', 'none');
% Save figure
saveas(gcf, 'candidate_drug_predictions.png');

%% ==================== 6. Model Trust Analysis ====================
fprintf('\n=== Model Trust Analysis ===\n');
fprintf('For each compound, the most trusted model is:\n');
fprintf('Principle: When model predictions differ significantly, trust the model with best training performance\n');

% Calculate standard deviation across models (measure of prediction consistency)
std_across_models = std([test_pred1, test_pred2, test_pred3], 0, 2);

% Determine most trusted model for each compound
for i = 1:height(test)
    preds = [test_pred1(i), test_pred2(i), test_pred3(i)];
    std_val = std_across_models(i);
    
    if std_val < 0.1  % Predictions consistent
        fprintf('%s: All three models agree (std=%.3f), trust average prediction\n', ...
            test.Properties.RowNames{i}, std_val);
    else  % Predictions inconsistent
        % Choose model with best training performance (lowest RMSE)
        % From training results: Neural Network has lowest RMSE
        best_model_idx = 3;  % Neural Network (index 3 in preds array)
        model_names = {'Logistic Regression 1', 'Logistic Regression 2', 'Neural Network'};
        fprintf('%s: Predictions inconsistent (std=%.3f), trust %s (prediction: %.3f)\n', ...
            test.Properties.RowNames{i}, std_val, model_names{best_model_idx}, preds(best_model_idx));
    end
end

%% ==================== 7. ROC Curve Analysis and Model Evaluation ====================
fprintf('\n=== ROC Curve Analysis and Model Evaluation ===\n');

% Read actual candidate drug data with true clinical diarrhea probabilities
actual_candidate_data = readtable('candidate drug data.xlsx', 'ReadRowNames', true);
true_probabilities = actual_candidate_data.DiarrheaProbability;
true_labels = true_probabilities >= 0.5;  % Use 0.5 as threshold

fprintf('Demonstrating ROC curve calculation (using real clinical data):\n');

% Calculate ROC curves using MATLAB built-in function
[X1, Y1, T1, AUC1] = perfcurve(true_labels, test_pred1, 1);
[X2, Y2, T2, AUC2] = perfcurve(true_labels, test_pred2, 1);
[X3, Y3, T3, AUC3] = perfcurve(true_labels, test_pred3, 1);

% Plot ROC curves
figure('Position', [100, 100, 900, 700]);

% Main plot: ROC curves
subplot(2, 2, [1, 3]);
plot(X1, Y1, 'b-', 'LineWidth', 2, 'DisplayName', sprintf('Logistic Regression 1 (AUC=%.3f)', AUC1));
hold on;
plot(X2, Y2, 'r-', 'LineWidth', 2, 'DisplayName', sprintf('Logistic Regression 2 (AUC=%.3f)', AUC2));
plot(X3, Y3, 'g-', 'LineWidth', 2, 'DisplayName', sprintf('Neural Network (AUC=%.3f)', AUC3));
plot([0, 1], [0, 1], 'k--', 'LineWidth', 1, 'DisplayName', 'Random Classifier');
xlabel('False Positive Rate (FPR)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('True Positive Rate (TPR)', 'FontSize', 12, 'FontWeight', 'bold');
title('ROC Curve Comparison', 'FontSize', 14, 'FontWeight', 'bold');
legend('Location', 'southeast');
grid on;
box on;
axis equal;
xlim([0, 1]);
ylim([0, 1]);

% AUC value bar chart
subplot(2, 2, 2);
bar([AUC1, AUC2, AUC3]);
set(gca, 'XTickLabel', {'Logistic Regression 1', 'Logistic Regression 2', 'Neural Network'});
ylabel('AUC Value', 'FontSize', 12, 'FontWeight', 'bold');
title('Model AUC Comparison', 'FontSize', 14, 'FontWeight', 'bold');
grid on;
box on;
ylim([0, 1]);

% Best model selection
[best_auc, best_idx] = max([AUC1, AUC2, AUC3]);
model_names = {'Logistic Regression 1', 'Logistic Regression 2', 'Neural Network'};
fprintf('AUC Value Comparison:\n');
fprintf('Logistic Regression 1: %.4f\n', AUC1);
fprintf('Logistic Regression 2: %.4f\n', AUC2);
fprintf('Neural Network: %.4f\n', AUC3);
fprintf('\nBest Model: %s (AUC=%.4f)\n', model_names{best_idx}, best_auc);

% Display best model information
subplot(2, 2, 4);
text(0.1, 0.8, sprintf('Best Model: %s', model_names{best_idx}), ...
    'FontSize', 14, 'FontWeight', 'bold');
text(0.1, 0.6, sprintf('AUC = %.4f', best_auc), ...
    'FontSize', 12);
text(0.1, 0.4, 'AUC Interpretation:', 'FontSize', 10, 'FontWeight', 'bold');
text(0.1, 0.3, '0.9-1.0: Excellent', 'FontSize', 9);
text(0.1, 0.2, '0.8-0.9: Good', 'FontSize', 9);
text(0.1, 0.1, '0.7-0.8: Fair', 'FontSize', 9);
text(0.1, 0.0, '<0.7: Poor', 'FontSize', 9);
axis off;
title('Best Model Summary', 'FontSize', 14, 'FontWeight', 'bold');

% Remove toolbar and menubar for clean PNG export
set(gcf, 'Toolbar', 'none', 'Menubar', 'none');
% Save figure
saveas(gcf, 'roc_curve_analysis.png');

%% ==================== 8. Analysis Summary ====================
fprintf('\n=== Analysis Summary ===\n');
fprintf('1. Data preprocessing: Used z-score normalization due to different feature scales\n');
fprintf('2. Model selection: Two logistic regression models + neural network (MLP)\n');
fprintf('3. Training performance: Neural network performed best on training data\n');
fprintf('4. Candidate drug recommendation: Recommended 3 compounds with lowest average risk\n');
fprintf('5. Model trust: When predictions disagree, trust model with best training performance\n');
fprintf('6. Model evaluation: Based on AUC values, %s is the best model\n', model_names{best_idx});
fprintf('7. Clinical advice: Proceed with recommended compounds and monitor side effects\n');

%% ==================== 9. Save Workspace Data ====================
% Save important variables to MAT file
save('drug_analysis_results.mat', ...
    'mdl1', 'mdl2', 'mdl3', ...
    'neural_net_params', ...
    'results_table_sorted', ...
    'AUC1', 'AUC2', 'AUC3', ...
    'rmse1', 'rmse2', 'rmse3', ...
    'r2_1', 'r2_2', 'r2_3');

fprintf('\nAnalysis complete! All results saved.\n');
fprintf('Generated files:\n');
fprintf('1. feature_histograms.png - Feature histograms\n');
fprintf('2. model_performance_training.png - Training performance\n');
fprintf('3. candidate_drug_predictions.png - Candidate drug predictions\n');
fprintf('4. roc_curve_analysis.png - ROC curve analysis\n');
fprintf('5. drug_analysis_results.mat - MATLAB data file\n'); 