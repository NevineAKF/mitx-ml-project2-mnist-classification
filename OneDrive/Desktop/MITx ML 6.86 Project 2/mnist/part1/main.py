import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.append("..")
from utils import *
from linear_regression import *
from svm import *
from softmax import *
from features import *
from kernel import *

#######################################################################
# 1. Introduction
#######################################################################

# Load MNIST data:
train_x, train_y, test_x, test_y = get_MNIST_data()
# Plot the first 20 images of the training set.
plot_images(train_x[0:20, :])

#######################################################################
# 2. Linear Regression with Closed Form Solution
#######################################################################

# We will train linear regression with different regularization values (lambda)
lambda_values = [1, 0.1, 0.01]

for lambda_factor in lambda_values:
    theta = closed_form(train_x, train_y, lambda_factor)
    
    # predict on the test set
    y_pred = test_x @ theta
    
    # round predictions to the nearest integer
    y_pred = np.round(y_pred)
    
    # clip predictions to stay within valid range [0, 9]
    y_pred = np.clip(y_pred, 0, 9)
    
    # compute test error: fraction of wrong predictions
    test_error = np.mean(y_pred != test_y)
    
    # display the result
    print(f"Error | lambda={lambda_factor} = {test_error:.4f}")



def run_linear_regression_on_MNIST(lambda_factor=1):
    """
    Trains linear regression, classifies test data, computes test error on test set

    Returns:
        Final test error
    """
    train_x, train_y, test_x, test_y = get_MNIST_data()
    train_x_bias = np.hstack([np.ones([train_x.shape[0], 1]), train_x])
    test_x_bias = np.hstack([np.ones([test_x.shape[0], 1]), test_x])
    theta = closed_form(train_x_bias, train_y, lambda_factor)
    test_error = compute_test_error_linear(test_x_bias, test_y, theta)
    return test_error


# Don't run this until the relevant functions in linear_regression.py have been fully implemented.
print('Linear Regression test_error =', run_linear_regression_on_MNIST(lambda_factor=1))


#######################################################################
# 3. Support Vector Machine
#######################################################################

# first fill out functions in svm.py, or the functions below will not work

def run_svm_one_vs_rest_on_MNIST():
    """
    Trains svm, classifies test data, computes test error on test set

    Returns:
        Test error for the binary svm
    """
    train_x, train_y, test_x, test_y = get_MNIST_data()
    train_y[train_y != 0] = 1
    test_y[test_y != 0] = 1
    pred_test_y = one_vs_rest_svm(train_x, train_y, test_x)
    test_error = compute_test_error_svm(test_y, pred_test_y)
    return test_error

print('SVM one vs. rest test_error:', run_svm_one_vs_rest_on_MNIST())




def run_multiclass_svm_on_MNIST():
    """
    Trains svm, classifies test data, computes test error on test set

    Returns:
        Test error for the binary svm
    """
    train_x, train_y, test_x, test_y = get_MNIST_data()
    pred_test_y = multi_class_svm(train_x, train_y, test_x)
    test_error = compute_test_error_svm(test_y, pred_test_y)
    return test_error

print('Multiclass SVM test_error:', run_multiclass_svm_on_MNIST())





#######################################################################
# 4. Multinomial (Softmax) Regression and Gradient Descent
#######################################################################


def run_softmax_on_MNIST(temp_parameter=1):
    """
    Trains softmax, classifies test data, computes test error, and plots cost function

    Runs softmax_regression on the MNIST training set and computes the test error using
    the test set. It uses the following values for parameters:
    alpha = 0.3
    lambda = 1e-4
    num_iterations = 150

    Saves the final theta to ./theta.pkl.gz

    Returns:
        Final test error
    """
    train_x, train_y, test_x, test_y = get_MNIST_data()
    theta, cost_function_history = softmax_regression(train_x, train_y, temp_parameter, alpha=0.3, lambda_factor=1.0e-4, k=10, num_iterations=150)
    plot_cost_function_over_time(cost_function_history)
    test_error = compute_test_error(test_x, test_y, theta, temp_parameter)
    # Save the model parameters theta obtained from calling softmax_regression to disk.
    if temp_parameter == 1:
        write_pickle_data(theta, "./theta.pkl.gz")

    return test_error

print('softmax test_error=', run_softmax_on_MNIST(temp_parameter=1))


for temp in [0.5, 1.0, 2.0]:
    error = run_softmax_on_MNIST(temp_parameter=temp)
    print(f"Error | T={temp} = {error:.4f}")










#######################################################################
# 6. Changing Labels
#######################################################################

def run_softmax_on_MNIST_mod3(temp_parameter=1):
    """
    Trains Softmax regression on digit (mod 3) classifications.

    See run_softmax_on_MNIST for more info.
    """
    # Load the data and the model parameters you already trained
    from softmax import update_y, compute_test_error_mod3
    train_x, train_y, test_x, test_y = get_MNIST_data()

    # Convert the labels into (mod 3)
    train_y_mod3, test_y_mod3 = update_y(train_y, test_y)
    
    theta, cost_function_history = softmax_regression(
        train_x, train_y_mod3, temp_parameter,
        alpha=0.3, lambda_factor=1.0e-4, k=3, num_iterations=150
    )

    # Compute test error for the mod 3 classification
    test_error_mod3 = compute_test_error_mod3(test_x, test_y, theta, temp_parameter)
    print("Error rate when trained on labels mod 3:", test_error_mod3)
    return test_error_mod3


print("softmax mod3 test_error =", run_softmax_on_MNIST_mod3(temp_parameter=1))


#######################################################################
# 7. Classification Using Manually Crafted Features
#######################################################################

## Dimensionality reduction via PCA ##

n_components = 18

train_x_centered, feature_means = center_data(train_x)
pcs = principal_components(train_x_centered)
train_pca = project_onto_PC(train_x, pcs, n_components, feature_means)
test_pca = project_onto_PC(test_x, pcs, n_components, feature_means)

# Train softmax regression on PCA features
theta, cost_function_history = softmax_regression(
    train_pca, train_y, temp_parameter=1, alpha=0.3, lambda_factor=1e-4, k=10, num_iterations=150
)
test_error_pca = compute_test_error(test_pca, test_y, theta, temp_parameter=1)
print("Test error with PCA-reduced data:", test_error_pca)

# Visualize PCA and reconstruction
plot_PC(train_x[range(0, 100), ], pcs, train_y[range(0, 100)], feature_means)

firstimage_reconstructed = reconstruct_PC(train_pca[0, ], pcs, n_components, train_x, feature_means)
plot_images(firstimage_reconstructed)
plot_images(train_x[0, ])

secondimage_reconstructed = reconstruct_PC(train_pca[1, ], pcs, n_components, train_x, feature_means)
plot_images(secondimage_reconstructed)
plot_images(train_x[1, ])






## Cubic Kernel ##

# Step 1: Compute 10-dimensional PCA representation for cubic features
train_pca10 = project_onto_PC(train_x, pcs, 10, feature_means)
test_pca10  = project_onto_PC(test_x, pcs, 10, feature_means)

# Step 2: Apply cubic feature mapping
train_cube = cubic_features(train_pca10)
test_cube  = cubic_features(test_pca10)

# Step 3: Train softmax on cubic features
theta, cost_function_history = softmax_regression(
    train_cube, train_y, temp_parameter=1, alpha=0.3,
    lambda_factor=1.0e-4, k=10, num_iterations=150
)

# Step 4: Evaluate test error
test_error_cube = compute_test_error(test_cube, test_y, theta, temp_parameter=1)
print("Test error with cubic kernel features:", test_error_cube)



#######################################################################
# 10. Polynomial SVM using scikit-learn
#######################################################################
from sklearn.svm import SVC

# Step 1: Use the same 10-dimensional PCA data
train_pca10 = project_onto_PC(train_x, pcs, 10, feature_means)
test_pca10  = project_onto_PC(test_x, pcs, 10, feature_means)

# Step 2: Train an SVM with a cubic (degree=3) polynomial kernel
svm_model = SVC(kernel='poly', degree=3, random_state=0)
svm_model.fit(train_pca10, train_y)

# Step 3: Predict and compute test error
pred_y = svm_model.predict(test_pca10)
test_error_svm = np.mean(pred_y != test_y)

print("Error rate for 10-dimensional PCA features using cubic polynomial svm =", test_error_svm)


#######################################################################
# 11. RBF SVM using scikit-learn
#######################################################################
from sklearn.svm import SVC

# Step 1: Reuse the same 10-dimensional PCA representation
train_pca10 = project_onto_PC(train_x, pcs, 10, feature_means)
test_pca10  = project_onto_PC(test_x, pcs, 10, feature_means)

# Step 2: Train RBF SVM
svm_rbf = SVC(kernel='rbf', random_state=0)
svm_rbf.fit(train_pca10, train_y)

# Step 3: Predict on test data and compute error rate
pred_y_rbf = svm_rbf.predict(test_pca10)
test_error_rbf = np.mean(pred_y_rbf != test_y)

print("Error rate for 10-dimensional PCA features using RBF SVM =", test_error_rbf)


