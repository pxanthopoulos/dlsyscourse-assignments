#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <iostream>

namespace py = pybind11;


void softmax_regression_epoch_cpp(const float *X, const unsigned char *y,
								  float *theta, size_t m, size_t n, size_t k,
								  float lr, size_t batch)
{
    /**
     * A C++ version of the softmax regression epoch code.  This should run a
     * single epoch over the data defined by X and y (and sizes m,n,k), and
     * modify theta in place.  Your function will probably want to allocate
     * (and then delete) some helper arrays to store the logits and gradients.
     *
     * Args:
     *     X (const float *): pointer to X data, of size m*n, stored in row
     *          major (C) format
     *     y (const unsigned char *): pointer to y data, of size m
     *     theta (float *): pointer to theta data, of size n*k, stored in row
     *          major (C) format
     *     m (size_t): number of examples
     *     n (size_t): input dimension
     *     k (size_t): number of classes
     *     lr (float): learning rate / SGD step size
     *     batch (int): SGD minibatch size
     *
     * Returns:
     *     (None)
     */

    /// BEGIN YOUR CODE
    for (size_t i = 0; i < m; i += batch) {
        size_t current_batch_size = std::min(batch, m - i);

        // Logits + exponentiate
        float *logits;
        logits = (float *)malloc(current_batch_size * k * sizeof(float));
        for (size_t ii = 0; ii < current_batch_size; ++ii) {
            for (size_t jj = 0; jj < k; ++jj) {
                logits[ii * k + jj] = 0.0f;
                for (size_t d = 0; d < n; ++d) {
                    logits[ii * k + jj] += X[(i + ii) * n + d] * theta[d * k + jj];
                }
                logits[ii * k + jj] = std::exp(logits[ii * k + jj]);
            }
        }

        // Normalize + subtract 1 for the correct class
        for (size_t ii = 0; ii < current_batch_size; ++ii) {
            float sum_exp = 0.0f;
            for (size_t jj = 0; jj < k; ++jj) {
                sum_exp += logits[ii * k + jj];
            }
            for (size_t jj = 0; jj < k; ++jj) {
                logits[ii * k + jj] /= sum_exp;
            }
            logits[ii * k + y[i + ii]] -= 1.0f;
        }

        // Compute gradient and update theta
        for (size_t d = 0; d < n; ++d) {
            for (size_t jj = 0; jj < k; ++jj) {
                float grad_sum = 0.0f;
                for (size_t ii = 0; ii < current_batch_size; ++ii) {
                    grad_sum += X[(i + ii) * n + d] * logits[ii * k + jj];
                }
                theta[d * k + jj] -= lr * grad_sum / current_batch_size;
            }
        }
    }
    /// END YOUR CODE
}


/**
 * This is the pybind11 code that wraps the function above.  It's only role is
 * wrap the function above in a Python module, and you do not need to make any
 * edits to the code
 */
PYBIND11_MODULE(simple_ml_ext, m) {
    m.def("softmax_regression_epoch_cpp",
    	[](py::array_t<float, py::array::c_style> X,
           py::array_t<unsigned char, py::array::c_style> y,
           py::array_t<float, py::array::c_style> theta,
           float lr,
           int batch) {
        softmax_regression_epoch_cpp(
        	static_cast<const float*>(X.request().ptr),
            static_cast<const unsigned char*>(y.request().ptr),
            static_cast<float*>(theta.request().ptr),
            X.request().shape[0],
            X.request().shape[1],
            theta.request().shape[1],
            lr,
            batch
           );
    },
    py::arg("X"), py::arg("y"), py::arg("theta"),
    py::arg("lr"), py::arg("batch"));
}
