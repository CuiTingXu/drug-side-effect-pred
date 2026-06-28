close all

% Below I have provided a skeletal outline for what we need, I will go into
% greater detail in the Lecture and Guided Study session. All the plots
% this will make are ugly, and will need to be improved.

%% IMPORTING DATA
% readtable function gets the data from an Excel sheet.
% ReadRowNames tells it to take the first column (drug name) as row names. 
% Sheet 1 contains the training data, the existing compounds.
% Sheet 2 contains our candidate compounds.
train = readtable('drug data.xlsx',Sheet=1,ReadRowNames=true);
test = readtable('drug data.xlsx',Sheet=2,ReadRowNames=true);
% column x from table T is accessed as T.x, returning a vector.

%% HISTOGRAMS
% histograms, like most things in MATLAB are easy!
figure % opens a figure window, otherwise the next plot will erase this one.
histogram(train.C_max,10)

figure
histogram(train.IC_50,10)
% these histograms are very ugly, need to add titles etc.

%% LOGISTIC REGRESSION MODELS
% mdlx = fitglm(trainingdata,modelspec,'Distribution',distributiontype)
% distribution is binomial, the probability of a Yes/No response.

% Linear modelspec says to make a linear combination of the input features.
mdl1 = fitglm(train, "Linear", 'Distribution','binomial')

% for model 2 we need a custom modelspec:
modelspec = "DiarrheaProbability ~ C_max/IC_50 - C_max"  
% no idea why but you need to subtract C_max to not include it in the model.
mdl2 = fitglm(train,modelspec, 'Distribution','binomial')

%% NEURAL NETWORK (MULTILAYER PERCEPTRON)
% Define the neural network, here I've used zscore. 
% You can try z-score of your own custom normalisation. 
% See how much difference it makes to the loss value at the end. 
% If you don't want to use zscore and the option
% you want isn't a default MATLAB function, you will need to do it by hand.
layers = [
    featureInputLayer(2,Normalization="zscore") % first value is number of input features
    fullyConnectedLayer(10) % this is our hidden layer
    reluLayer % which we then implement ReLU onto (note some languages would have this in the previous one)
    fullyConnectedLayer(1) % output layer, a single real number
    sigmoidLayer]; % we then apply sigmoid to map this to (0,1)

% defining the options, features and target
% features are the input data, and target is the actual output, that the model will try to recreate
options = trainingOptions("adam",MaxEpochs=N); % ADAM is pretty standard. Pick number of epochs to avoid overfitting. 
features = [train.C_max train.IC_50]; % makes an array of input features
target = train.DiarrheaProbability; 
mdl3 = trainnet(features,target,layers,"binary-crossentropy",options)

%% USING THE MODELS
% predict(modelname, input) works for all 3 model types. 
% Input can be a single pair of values or a matrix of values (see below).
predict(mdl1, [600,5])
predict(mdl2, [600,5])
predict(mdl3, [600,5])
% note that C_max = 600, IC_50 = 5 was just for this example.

%% TEST DATA ANALYSIS
% I have only done the analysis for a single model, you will need to do the
% others (can just repeat the code 3 times, or come up with a matrix
% implementation).
actualcandidatedata = readtable("candidate drug data.xlsx",ReadRowNames=true);
truthfeatures = [actualcandidatedata.C_max actualcandidatedata.IC_50];
preds = predict(mdl2,truthfeatures);

% preallocating the vectors of TPR and FPR for increasing threshold
TPR = zeros(11,1);
FPR = zeros(11,1);

% I have provided this function as it is quite messy.
% I will explain what it does in Lecture/Guided Study depending on time.
for j = 1:11
    T = (j-1)/10; %T = (0,0.1,...,0.9,1)
    
    modelclass = preds >= T;
    realclass = actualcandidatedata.DiarrheaProbability >= T;

    truepos = 0;
    falsepos = 0;
    trueneg = 0;
    falseneg = 0;
    
    for i = 1:10
        if modelclass(i) == 1 && realclass(i) == 1
            truepos = truepos + 1;
        elseif modelclass(i) == 1 && realclass(i) == 0
            falsepos = falsepos + 1;
        elseif modelclass(i) == 0 && realclass(i) == 0
            trueneg = trueneg + 1;
        elseif modelclass(i) == 0 && realclass(i) == 1
            falseneg = falseneg + 1;
        end
    end
    
    % the first two if clauses are to anchor the plot at (0,0) and (1,1)
    % for extreme values of the threshold
    if truepos == 0 && falseneg == 0
        TPR(j) = 0;
        FPR(j) = 0;
    elseif falsepos == 0 && trueneg == 0
        TPR(j) = 1;
        FPR(j) = 1;
    else
        TPR(j) = truepos / (truepos + falseneg);
        FPR(j) = falsepos / (falsepos + trueneg);
    end
end

% trapz(X,Y) is a function that integrates under the curve defined by the pair
% X,Y, which is what we need. This is negative, as increasing the threshold
% moves the curve to the left.
AUC = - trapz(FPR,TPR)
%% PLOTTING ROC
% come up with a suitable plot! plot(X,Y) will plot a line.
figure
plot(FPR,TPR)