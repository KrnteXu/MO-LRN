import os
import time
import math
import pickle
import inspect
import numpy as np
import torch
import logging
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.axes_grid1 import make_axes_locatable
from tqdm import tqdm
import time
import math
import matplotlib.pyplot as plt

from . import gpr
from .dataset import DataSet
from .util import *

logger = logging.getLogger('mogptk')

class Kernels(dict):
    __getattr__ = dict.get

kernels = Kernels({
    'White': gpr.WhiteKernel,
    'Constant': gpr.ConstantKernel,
    'Linear': gpr.LinearKernel,
    'Polynomial': gpr.PolynomialKernel,
    'Function': gpr.FunctionKernel,
    'Exponential': gpr.ExponentialKernel,
    'Exp': gpr.ExponentialKernel,
    'SquaredExponential': gpr.SquaredExponentialKernel,
    'SqExp': gpr.SquaredExponentialKernel,
    'SE': gpr.SquaredExponentialKernel,
    'RBF': gpr.SquaredExponentialKernel,
    'RationalQuadratic': gpr.RationalQuadraticKernel,
    'RQ': gpr.RationalQuadraticKernel,
    'Periodic': gpr.PeriodicKernel,
    'ExpSineSquared': gpr.PeriodicKernel,
    'LocallyPeriodic': gpr.LocallyPeriodicKernel,
    'Cosine': gpr.CosineKernel,
    'Sinc': gpr.SincKernel,
    'Spectral': gpr.SpectralKernel,
    'SpectralMixture': gpr.SpectralMixtureKernel,
    'Matern': gpr.MaternKernel,
    'IndependentMultiOutput': gpr.IndependentMultiOutputKernel,
    'IMO': gpr.IndependentMultiOutputKernel,
    'MultiOutputLowRankNonstationary': gpr.MultiOutputLRNKernelReal,
    'MOLRN': gpr.MultiOutputLRNKernelReal,
})

def LoadModel(filename):
    """
    Load model from a given file that was previously saved with `model.save()`.

    Args:
        filename (str): File name to load from.

    Examples:
        >>> LoadModel('filename')
    """
    filename += ".npy" 
    with open(filename, 'rb') as r:
        return pickle.load(r)

class Exact:
    """
    Exact inference for Gaussian process regression.

    Args:
        variance (float): Variance of the Gaussian likelihood.
        jitter (float): Jitter added before calculating a Cholesky.
    """
    def __init__(self, variance=None, data_variance=None, jitter=1e-5):
        self.variance = variance
        self.data_variance = data_variance
        self.jitter = jitter

    def _build(self, kernel, x, y, y_err=None, mean=None):
        variance = self.variance
        if variance is None:
            if kernel.output_dims is not None:
                variance = [1.0] * kernel.output_dims
            else:
                variance = 1.0
        data_variance = self.data_variance
        if data_variance is None and y_err is not None:
            data_variance = y_err**2
        model = gpr.Exact(kernel, x, y, variance=variance, data_variance=data_variance, jitter=self.jitter, mean=mean)
        return model

class Snelson:
    """
    Inference using Snelson and Ghahramani 2005 for Gaussian process regression.

    Args:
        inducing_points (int,list): Number of inducing points or the locations of the inducing points.
        init_inducing_points (str): Method for initialization of inducing points, can be `grid`, `random`, or `density`.
        variance (float): Variance of the Gaussian likelihood.
        jitter (float): Jitter added before calculating a Cholesky.
    """
    def __init__(self, inducing_points=10, init_inducing_points='grid', variance=None, jitter=1e-6):
        self.inducing_points = inducing_points
        self.init_inducing_points = init_inducing_points
        self.variance = variance
        self.jitter = jitter

    def _build(self, kernel, x, y, y_err=None, mean=None):
        if self.variance is None:
            self.variance = 1.0
            if kernel.output_dims is not None:
                self.variance = [1.0] * kernel.output_dims
        return gpr.Snelson(kernel, x, y, Z=self.inducing_points, Z_init=self.init_inducing_points, variance=self.variance, jitter=self.jitter, mean=mean)

class OpperArchambeau:
    """
    Inference using Opper and Archambeau 2009 for Gaussian process regression.

    Args:
        likelihood (gpr.Likelihood): Likelihood $p(y|f)$.
        jitter (float): Jitter added before calculating a Cholesky.
    """
    def __init__(self, likelihood=gpr.GaussianLikelihood(1.0), jitter=1e-6):
        self.likelihood = likelihood
        self.jitter = jitter

    def _build(self, kernel, x, y, y_err=None, mean=None):
        return gpr.OpperArchambeau(kernel, x, y, likelihood=self.likelihood, jitter=self.jitter, mean=mean)

class Titsias:
    """
    Inference using Titsias 2009 for Gaussian process regression.

    Args:
        inducing_points (int,list): Number of inducing points or the locations of the inducing points.
        init_inducing_points (str): Method for initialization of inducing points, can be `grid`, `random`, or `density`.
        variance (float): Variance of the Gaussian likelihood.
        jitter (float): Jitter added before calculating a Cholesky.
    """
    def __init__(self, inducing_points=10, init_inducing_points='grid', variance=1.0, jitter=1e-6):
        self.inducing_points = inducing_points
        self.init_inducing_points = init_inducing_points
        self.variance = variance
        self.jitter = jitter

    def _build(self, kernel, x, y, y_err=None, mean=None):
        return gpr.Titsias(kernel, x, y, Z=self.inducing_points, Z_init=self.init_inducing_points, variance=self.variance, jitter=self.jitter, mean=mean)

class Hensman:
    """
    Inference using Hensman 2015 for Gaussian process regression.

    Args:
        inducing_points (int,list): Number of inducing points or the locations of the inducing points. By default the non-sparse Hensman model is used.
        init_inducing_points (str): Method for initialization of inducing points, can be `grid`, `random`, or `density`.
        likelihood (gpr.Likelihood): Likelihood $p(y|f)$.
        jitter (float): Jitter added before calculating a Cholesky.
    """
    def __init__(self, inducing_points=None, init_inducing_points='grid', likelihood=gpr.GaussianLikelihood(0.1), jitter=1e-6):
        self.inducing_points = inducing_points
        self.init_inducing_points = init_inducing_points
        self.likelihood = likelihood
        self.jitter = jitter

    def _build(self, kernel, x, y, y_err=None, mean=None):
        if self.inducing_points is None:
            return gpr.Hensman(kernel, x, y, likelihood=self.likelihood, jitter=self.jitter, mean=mean)
        return gpr.SparseHensman(kernel, x, y, Z=self.inducing_points, Z_init=self.init_inducing_points, likelihood=self.likelihood, jitter=self.jitter, mean=mean)

class Model:
    def __init__(self, dataset, kernel, inference=Exact(), mean=None, name=None):
        """
        Model is the base class for multi-output Gaussian process models.

        Args:
            dataset (mogptk.dataset.DataSet, mogptk.data.Data): `DataSet` with `Data` objects for all the channels. When a (list or dict of) `Data` object is passed, it will automatically be converted to a `DataSet`.
            kernel (mogptk.gpr.kernel.Kernel): The kernel class.
            inference: Gaussian process inference model to use, such as `mogptk.Exact`.
            mean (mogptk.gpr.mean.Mean): The mean class.
            name (str): Name of the model.

        Attributes:
            dataset (mogptk.dataset.DataSet): Dataset.
            gpr (mogptk.gpr.model.Model): GPR model.
            times (numpy.ndarray): Training times of shape (iters,).
            losses (numpy.ndarray): Losses of shape (iters,).
            errors (numpy.ndarray): Errors of shape (iters,).
        """
        
        if not isinstance(dataset, DataSet):
            dataset = DataSet(dataset)
        if dataset.get_output_dims() == 0:
            raise ValueError("dataset must have at least one channel")
        names = [name for name in dataset.get_names() if name is not None]
        if len(set(names)) != len(names):
            raise ValueError("all data channels must have unique names")

        #for j, channel in enumerate(dataset):
        #    for dim in range(channel.get_input_dims()):
        #        xran = np.max(channel.X[:,dim]) - np.min(channel.X[:,dim])
        #        if xran < 1e-3:
        #            logger.warning("Very small X range may give problems, it is suggested to scale up your X axis for channel %d" % j)
        #        elif 1e4 < xran:
        #            logger.warning("Very large X range may give problems, it is suggested to scale down your X axis for channel %d" % j)

        self.name = name
        self.dataset = dataset
        self.is_multioutput = kernel.output_dims is not None

        X, Y = self.dataset.get_train_data()
        x, y = self._to_kernel_format(X, Y)

        y_err = None
        if all(channel.Y_err is not None for channel in self.dataset):
            Y_err = [channel.Y_err[channel.mask] for channel in self.dataset]
            Y_err_lower = [self.dataset[j].Y_transformer.forward(Y[j] - Y_err[j], X[j]) for j in range(len(self.dataset))]
            Y_err_upper = [self.dataset[j].Y_transformer.forward(Y[j] + Y_err[j], X[j]) for j in range(len(self.dataset))]
            y_err_lower = np.concatenate(Y_err_lower, axis=0)
            y_err_upper = np.concatenate(Y_err_upper, axis=0)
            y_err = (y_err_upper-y_err_lower)/2.0 # TODO: strictly incorrect: takes average error after transformation
        self.gpr = inference._build(kernel, x, y, y_err, mean)

        self.iters = 0
        self.times = np.zeros(0)
        self.losses = np.zeros(0)
        self.errors = np.zeros(0)

    ################################################################

    def __str__(self):
        s = 'Model: %s\n' % self.gpr._get_name()
        s += '‣ Kernel: %s\n' % self.gpr.kernel._get_name()
        s += '‣ Likelihood: %s\n' % self.gpr.likelihood._get_name()
        if self.gpr.mean is not None:
            s += '‣ Mean: %s\n' % self.gpr.mean._get_name()
        s += '‣ Parameters: %d\n' % self.num_parameters()
        for p in self.gpr.parameters():
            s += '  - %s %s\n' % (p._name, p.shape)
        s += '‣ Channels: %d\n' % len(self.dataset)
        s += '‣ Training points: %d\n' % self.num_training_points()
        return s

    def print_parameters(self):
        """
        Print the parameters of the model in a table.

        Examples:
            >>> model.print_parameters()
        """
        self.gpr.print_parameters()

    def get_parameters(self):
        print("DEPRECATED: use model.parameters() instead of model.get_parameters()")
        return self.parameters()

    def parameters(self):
        """
        Returns all parameters of the kernel.

        Returns:
            list: mogptk.gpr.parameter.Parameter

        Examples:
            >>> params = model.parameters()
        """
        return self.gpr.parameters()

    def copy_parameters(self, other):
        print("DEPRECATED: use model.load_kernel_parameters() instead of model.copy_parameters()")
        self.load_kernel_parameters()

    def load_kernel_parameters(self, other):
        """
        Load the kernel parameters from another model.

        Examples:
            >>> params = model.load_kernel_parameters(model2)
        """
        if not isinstance(other, Model):
            raise ValueError("other must be of type Model")
        if type(self.gpr.kernel) != type(other.gpr.kernel):
            raise ValueError("other must have the same kernel")

        self.gpr.kernel.load_state_dict(other.gpr.kernel.state_dict())

    def num_parameters(self):
        """
        Returns the number of trainable parameters.

        Returns:
            int: Number of parameters.

        Examples:
            >>> n = model.num_parameters()
        """
        #return sum([p.num_parameters if p.train else 0 for p in self.gpr.parameters()])
        # In mogptk/model.py, line 311
        return sum([p.num_parameters if p.requires_grad else 0 for p in self.gpr.parameters()])
        

    def num_training_points(self):
        """
        Returns the number of training data points.

        Returns:
            int: Number of data points.

        Examples:
            >>> n = model.num_training_points()
        """
        return sum([len(channel.get_train_data()[1]) for channel in self.dataset])

    def save(self, filename):
        """
        Save the model to a given file that can then be loaded using `LoadModel()`.

        Args:
            filename (str): File name to save to, automatically appends '.npy'.

        Examples:
            >>> model.save('filename')
        """
        filename += ".npy" 
        try:
            os.remove(filename)
        except OSError:
            pass
        with open(filename, 'wb') as w:
            pickle.dump(self, w)

    def log_marginal_likelihood(self):
        """
        Returns the log marginal likelihood of the kernel and its data and parameters. When using the exact model the calculation of the log marginal likelihood is tractable and thus exact. For other models this is an approximation of the real log marginal likelihood.

        Returns:
            float: The current log marginal likelihood.

        Examples:
            >>> model.log_marginal_likelihood()
        """
        return float(self.gpr.log_marginal_likelihood())

    def BIC(self):
        """
        Returns the Bayesian information criterion.

        Returns:
            float: BIC.

        Examples:
            >>> model.BIC()
        """
        return self.num_parameters()*np.log(self.num_training_points()) - 2.0*self.log_marginal_likelihood()

    def AIC(self):
        """
        Returns the Akaike information criterion.

        Returns:
            float: AIC.

        Examples:
            >>> model.AIC()
        """
        return 2.0*self.num_parameters() - 2.0*self.log_marginal_likelihood()

    def loss(self):
        """
        Returns the loss of the kernel and its data and parameters.

        Returns:
            float: The current loss.

        Examples:
            >>> model.loss()
        """
        return float(self.gpr.loss())

    def error(self, method='MAE', use_all_data=False):
        """
        Returns the error of the kernel prediction with the removed data points in the data set.

        Args:
            method (str,function): Error calculation method, such as MAE, MAPE, sMAPE, MSE, or RMSE. When a function is given, it should have parameters (y_true,y_pred).

        Returns:
            float: The current error.

        Examples:
            >>> model.error()
        """

        if callable(method) and len(inspect.signature(method).parameters) == 1:
            return method(self)

        # get data
        if use_all_data or not any(self.dataset.has_test_data()):
            X, Y_true = self.dataset.get_data()
        else:
            X, Y_true = self.dataset.get_test_data()

        # predict
        x  = self._to_kernel_format(X)
        y_pred = self.gpr.predict_y(x)
        y_pred = y_pred.cpu().numpy()

        # transform to original
        i = 0
        Y_pred = []
        for j in range(self.dataset.get_output_dims()):
            N = X[j].shape[0]
            Y_pred.append(self.dataset[j].Y_transformer.backward(np.squeeze(y_pred[i:i+N]), X[j]))
            i += N

        # flatten
        y_true = np.concatenate(Y_true)
        y_pred = np.concatenate(Y_pred)

        if callable(method):
            return method(y_true, y_pred)
        elif method.lower() == 'mae':
            return mean_absolute_error(y_true, y_pred)
        elif method.lower() == 'mape':
            return mean_absolute_percentage_error(y_true, y_pred)
        elif method.lower() == 'smape':
            return symmetric_mean_absolute_percentage_error(y_true, y_pred)
        elif method.lower() == 'mse':
            return mean_squared_error(y_true, y_pred)
        elif method.lower() == 'rmse':
            return root_mean_squared_error(y_true, y_pred)
        else:
            raise ValueError("valid error calculation methods are MAE, MAPE, sMAPE, MSE, and RMSE")

    def train(self, method='Adam', iters=500, verbose=False, error=None, plot=False, jit=None,
              **kwargs):
        """
        Trains the model by optimizing the (hyper)parameters of the kernel to approach the training data.

        Args:
            method (str): Optimizer to use such as LBFGS, Adam, Adagrad, or SGD.
            iters (int): Number of iterations, or maximum in case of LBFGS optimizer.
            verbose (bool): Print verbose output about the state of the optimizer.
            error (str,function): Calculate prediction error for each iteration by the given method, such as MAE, MAPE, sMAPE, MSE, or RMSE. When a function is given, it should have parameters (y_true,y_pred) or (y_true,y_pred,model).
            plot (bool): Plot the loss and, if error is data set, the error of the test data points.
            jit (bool): Use the PyTorch JIT trace functionality to improve performance, enabled by default when iters >= 1000.
            **kwargs (dict): Additional dictionary of parameters passed to the PyTorch optimizer. 

        Returns:
            numpy.ndarray: Losses for all iterations.
            numpy.ndarray: Errors for all iterations. Only if `error` is set, otherwise zero.

        Examples:
            >>> model.train()
            
            >>> model.train(method='lbfgs', tolerance_grad=1e-10, tolerance_change=1e-12)
            
            >>> model.train(method='adam', lr=0.5)
        """
        error_use_all_data = False
        if error is not None and all(not channel.has_test_data() for channel in self.dataset):
            error_use_all_data = True

        if callable(error):
            if len(inspect.signature(error).parameters) == 1:
                e = error(self)
            else:
                e = error(np.zeros((1,1)), np.zeros((1,1)))
            if not isinstance(e, float) and (not isinstance(e, np.ndarray) or e.size != 1):
                raise ValueError("error function must return a float")

        if method.lower() in ('l-bfgs', 'lbfgs', 'l-bfgs-b', 'lbfgsb'):
            method = 'LBFGS'
        elif method.lower() == 'adam':
            method = 'Adam'
        elif method.lower() == 'sgd':
            method = 'SGD'
        elif method.lower() == 'adagrad':
            method = 'AdaGrad'
        else:
            raise ValueError('optimizer must be LBFGS, Adam, SGD, or AdaGrad')

        if verbose:
            print('Starting optimization using', method)
            print('‣ Model: %s' % self.gpr.name())
            print('  ‣ Kernel: %s' % self.gpr.kernel.name())
            print('  ‣ Likelihood: %s' % self.gpr.likelihood.name())
            if self.gpr.mean is not None:
                print('  ‣ Mean: %s' % self.gpr.mean.name())
            print('‣ Channels: %d' % len(self.dataset))
            print('‣ Parameters: %d' % self.num_parameters())
            print('‣ Training points: %d' % self.num_training_points())
            print('‣ Iterations: %d' % iters)

        iter_offset = 0
        times = np.zeros((iters+1,))
        losses = np.zeros((iters+1,))
        errors = np.zeros((iters+1,))
        if self.times.shape[0] != 0:
            iter_offset = self.times.shape[0]-1
            times = np.concatenate((self.times[:-1],times))
            losses = np.concatenate((self.losses[:-1],losses))
            errors = np.concatenate((self.errors[:-1],errors))
        initial_time = time.time()
        progress_time = 0.0

        if jit is not None or iter_offset == 0:
            if jit is None:
                jit = 1000 <= iters
            if jit:
                self.gpr.compile()
            else:
                self.gpr.compiled_forward = None

        iters_len = 1 if iters == 0 else int(math.log10(iter_offset+iters)) + 1
        def progress(i, loss, last=False):
            nonlocal progress_time

            elapsed_time = time.time() - initial_time
            write = verbose and (last or 0.0 <= elapsed_time-progress_time)
            i += iter_offset
            times[i] = elapsed_time
            losses[i] = loss
            warmup = ' (warmup)' if jit and iter_offset == 0 and i < 2 else ''
            if error is not None:
                errors[i] = float(self.error(error, error_use_all_data))
                if write:
                    print("  %*d/%*d %s  loss=%12g  error=%12g%s" % (iters_len, i, iters_len, iter_offset+iters, _format_time(elapsed_time), losses[i], errors[i], warmup))
            elif write:
                print("  %*d/%*d %s  loss=%12g%s" % (iters_len, i, iters_len, iter_offset+iters, _format_time(elapsed_time), losses[i], warmup))

            if write:
                progress_time += 10.0 + float(int((elapsed_time-progress_time)/10.0))*10.0

        if method == 'LBFGS':
            if not 'max_iter' in kwargs:
                kwargs['max_iter'] = iters
            else:
                iters = kwargs['max_iter']
            optimizer = torch.optim.LBFGS(self.gpr.parameters(), **kwargs)

            def loss():
                i = int(optimizer.state_dict()['state'][0]['func_evals'])
                loss = self.loss()
                progress(i, loss)
                return loss
            optimizer.step(loss)
            iters = int(optimizer.state_dict()['state'][0]['func_evals'])
        else:
            if method == 'Adam':
                optimizer = torch.optim.Adam(self.gpr.parameters(), **kwargs)
            elif method == 'SGD':
                optimizer = torch.optim.SGD(self.gpr.parameters(), **kwargs)
            elif method == 'AdaGrad':
                optimizer = torch.optim.Adagrad(self.gpr.parameters(), **kwargs)

            for i in range(iters):
                progress(i, self.loss())
                optimizer.step()
        progress(iters, self.loss(), last=True)

        if verbose:
            elapsed_time = time.time() - initial_time
            print('Optimization finished in %s' % _format_duration(elapsed_time))

        self.iters = iter_offset+iters
        self.times = times[:iter_offset+iters+1]
        self.losses = losses[:iter_offset+iters+1]
        if error is not None:
            self.errors = errors[:iter_offset+iters+1]
        if plot:
            self.plot_losses()
        return losses, errors
    

    def train_with_validation(self, validation_data=None, method='Adam', iters=500, 
                          val_frequency=10, early_stopping=False, patience=50, 
                          monitor='val_rmse', verbose=False, plot=False, lr=0.01,
                          weight_decay=0.0, save_best_model=True):
        """
        Trains the model by optimizing the (hyper)parameters with validation set evaluation,
        using Adam or AdamW optimizer.

        Args:
            validation_data (tuple, optional): Tuple of (X_val, Y_val) for validation. 
                                            If None, validation will be skipped.
            method (str): 'Adam' or 'AdamW'.
            iters (int): Number of iterations.
            val_frequency (int): Frequency of validation evaluation (every N iterations).
            early_stopping (bool): Whether to use early stopping based on validation metrics.
            patience (int): Number of iterations to wait for improvement before early stopping.
            monitor (str): Metric to monitor for early stopping ('val_mae', 'val_rmse', 'val_mape', 'val_nmae').
            verbose (bool): Print verbose output about the state of the optimizer.
            plot (bool): Plot the loss and validation metrics.
            lr (float): Learning rate for optimizer.
            weight_decay (float): Weight decay (L2 penalty) for AdamW.
            save_best_model (bool): Save the best model parameters during training.

        Returns:
            dict: Dictionary containing training history with keys:
                - 'times': Array of elapsed times
                - 'losses': Array of training losses
                - 'val_mae': Array of validation MAE values (if validation_data provided)
                - 'val_rmse': Array of validation RMSE values (if validation_data provided)
                - 'val_mape': Array of validation MAPE values (if validation_data provided)
                - 'val_nmae': Array of validation NMAE values (if validation_data provided)
                - 'best_iteration': Index of best iteration based on monitored metric
                - 'best_metrics': Dictionary of best validation metrics
        """
        # Define helper functions for calculating multiple error metrics
        def mean_absolute_error(y_true, y_pred):
            """Calculate Mean Absolute Error."""
            return np.mean(np.abs(y_true - y_pred))
        
        def mean_squared_error(y_true, y_pred):
            """Calculate Mean Squared Error."""
            return np.mean(np.square(y_true - y_pred))
        
        def root_mean_squared_error(y_true, y_pred):
            """Calculate Root Mean Squared Error."""
            return np.sqrt(mean_squared_error(y_true, y_pred))
        
        def mean_absolute_percentage_error(y_true, y_pred):
            """Calculate Mean Absolute Percentage Error."""
            # Avoid division by zero
            mask = np.abs(y_true) > 1e-10
            return 100 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))
        
        def normalized_mean_absolute_error(y_true, y_pred):
            """Calculate Normalized Mean Absolute Error."""
            y_range = np.max(y_true) - np.min(y_true)
            if y_range > 0:
                return mean_absolute_error(y_true, y_pred) / y_range
            else:
                return mean_absolute_error(y_true, y_pred)
    
        def calculate_validation_metrics(x_val, y_true_val):
            """Calculate all validation metrics at once."""
            # Predict using the current model
            y_pred_val = self.predict(x_val)
            
            # Calculate metrics
            metrics = {
                'val_mae': mean_absolute_error(y_true_val, y_pred_val),
                'val_rmse': root_mean_squared_error(y_true_val, y_pred_val),
                'val_mape': mean_absolute_percentage_error(y_true_val, y_pred_val),
                'val_nmae': normalized_mean_absolute_error(y_true_val, y_pred_val)
            }
            return metrics
    
        # Setup early stopping if enabled
        class EarlyStopping:
            """Early stopping handler."""
            def __init__(self, patience=50, monitor='val_rmse'):
                self.patience = patience
                self.monitor = monitor
                self.best_value = float('inf')  # For minimization
                self.wait = 0
                self.best_state = None
                self.best_iteration = 0
                self.best_metrics = None
                
            def check(self, i, metrics, model):
                """Check if training should stop."""
                current = metrics[self.monitor]
                
                if current < self.best_value:
                    self.best_value = current
                    self.wait = 0
                    self.best_iteration = i
                    self.best_metrics = metrics.copy()
                    if save_best_model:
                        self.best_state = {k: v.clone() for k, v in model.gpr.state_dict().items()}
                    return False
                else:
                    self.wait += 1
                    return self.wait >= self.patience
        
        # Validate method selection
        if method.lower() == 'adam':
            method = 'Adam'
        elif method.lower() == 'adamw':
            method = 'AdamW'
        else:
            raise ValueError('optimizer must be Adam or AdamW')
        
        # Process validation data if provided
        has_validation = validation_data is not None
        x_val, y_true_val = None, None
        
        if has_validation:
            x_val, y_true_val = validation_data
            
            # Convert validation data to flat arrays if needed
            if isinstance(y_true_val, list):
                y_true_val = np.concatenate(y_true_val)
        
        # Initialize early stopping if enabled
        early_stopper = None
        if early_stopping and has_validation:
            early_stopper = EarlyStopping(patience=patience, monitor=monitor)
        
        # Print verbose information
        if verbose:
            print(f'Starting optimization using {method}')
            print('‣ Model: %s' % self.gpr.name())
            print('  ‣ Kernel: %s' % self.gpr.kernel.name())
            print('  ‣ Likelihood: %s' % self.gpr.likelihood.name())
            if self.gpr.mean is not None:
                print('  ‣ Mean: %s' % self.gpr.mean.name())
            print('‣ Channels: %d' % len(self.dataset))
            print('‣ Parameters: %d' % self.num_parameters())
            print('‣ Training points: %d' % self.num_training_points())
            print(f'‣ Learning rate: {lr}')
            if method == 'AdamW':
                print(f'‣ Weight decay: {weight_decay}')
            print('‣ Iterations: %d' % iters)
            if has_validation:
                print('‣ Validation frequency: every %d iterations' % val_frequency)
                if early_stopping:
                    print('‣ Early stopping: True (patience=%d, monitor=%s)' % (patience, monitor))
        
        # Initialize history tracking
        iter_offset = 0
        times = np.zeros((iters+1,))
        losses = np.zeros((iters+1,))
        
        # Initialize validation metrics if needed
        val_metrics_history = {}
        if has_validation:
            metrics_names = ['val_mae', 'val_rmse', 'val_mape', 'val_nmae']
            for metric in metrics_names:
                val_metrics_history[metric] = np.zeros((iters+1,))
        
        # Continue from previous training if available
        if hasattr(self, 'times') and self.times.shape[0] != 0:
            iter_offset = self.times.shape[0]-1
            times = np.concatenate((self.times[:-1], times))
            losses = np.concatenate((self.losses[:-1], losses))
        
        # Initialize timers
        initial_time = time.time()
        progress_time = 0.0
        
        # Format for progress display
        iters_len = 1 if iters == 0 else int(math.log10(iter_offset+iters)) + 1
    
        # Progress tracking function
        def progress(i, loss, validation=False, last=False):
            nonlocal progress_time
            
            elapsed_time = time.time() - initial_time
            write = verbose and (last or validation or 0.0 <= elapsed_time-progress_time)
            i += iter_offset
            times[i] = elapsed_time
            losses[i] = loss
            
            # Calculate validation metrics if needed
            if has_validation and (validation or last):
                with torch.no_grad():
                    val_metrics = calculate_validation_metrics(x_val, y_true_val)
                    
                    # Store metrics in history
                    for metric, value in val_metrics.items():
                        val_metrics_history[metric][i] = value
                    
                    # Check early stopping
                    if early_stopping and early_stopper.check(i, val_metrics, self):
                        if verbose:
                            print("\nEarly stopping triggered. Best iteration was %d with %s = %.6f" % 
                                (early_stopper.best_iteration, monitor, early_stopper.best_value))
                        return True  # Signal to stop training
                    
                    # Print progress with validation metrics
                    if write:
                        print("  %*d/%*d %s  loss=%12g  val_mae=%12g  val_rmse=%12g  val_mape=%12g  val_nmae=%12g" % 
                            (iters_len, i, iters_len, iter_offset+iters, _format_time(elapsed_time), 
                            losses[i], val_metrics['val_mae'], val_metrics['val_rmse'], 
                            val_metrics['val_mape'], val_metrics['val_nmae']))
            elif write:
                print("  %*d/%*d %s  loss=%12g" % 
                    (iters_len, i, iters_len, iter_offset+iters, _format_time(elapsed_time), losses[i]))
            
            if write:
                progress_time += 10.0 + float(int((elapsed_time-progress_time)/10.0))*10.0
            
            return False  # Continue training
        
        # Initialize optimizer
        if method == 'Adam':
            optimizer = torch.optim.Adam(self.gpr.parameters(), lr=lr)
        else:  # AdamW
            optimizer = torch.optim.AdamW(self.gpr.parameters(), lr=lr, weight_decay=weight_decay)
        
        # Training loop
        i = 0
        stopped_early = False
        
        while i < iters and not stopped_early:
            validation_step = (i % val_frequency == 0)
            
            # Check if we should stop early
            if validation_step:
                current_loss = self.loss()
                stopped_early = progress(i, current_loss, validation=True)
                if stopped_early:
                    break
            
            # Optimization step
            optimizer.zero_grad()
            loss = self.loss()
            loss.backward()
            optimizer.step()
            
            i += 1
        
        # Final progress update
        if not stopped_early:
            progress(min(i, iters), self.loss(), validation=True, last=True)
        
        # Finalize training
        if verbose:
            elapsed_time = time.time() - initial_time
            print('Optimization finished in %s' % _format_duration(elapsed_time))
        
        # Update model attributes
        self.iters = iter_offset + min(i, iters)
        self.times = times[:self.iters+1]
        self.losses = losses[:self.iters+1]
        
        # Prepare return values
        history = {
            'times': self.times,
            'losses': self.losses
        }
        
        # Add validation metrics to history
        if has_validation:
            for metric in val_metrics_history:
                history[metric] = val_metrics_history[metric][:self.iters+1]
        
        # Restore best model if early stopping was used
        if early_stopping and has_validation and save_best_model and early_stopper.best_state is not None:
            self.gpr.load_state_dict(early_stopper.best_state)
            history['best_iteration'] = early_stopper.best_iteration
            history['best_metrics'] = early_stopper.best_metrics
        
        # Plot training progress if requested
        if plot:
            self._plot_training_history(history)
        
        return history

    def _plot_training_history(self, history):
        """
        Plot training loss and validation metrics.
        
        Args:
            history (dict): Training history dictionary.
        """
        import matplotlib.pyplot as plt
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        # Plot training loss
        axes[0].plot(history['times'], history['losses'], 'b-')
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel('Loss')
        axes[0].grid(True)
        
        # Check if validation metrics are available
        has_validation = 'val_mae' in history
        
        if has_validation:
            # Plot validation MAE
            axes[1].plot(history['times'], history['val_mae'], 'r-')
            axes[1].set_title('Validation MAE')
            axes[1].set_xlabel('Time (s)')
            axes[1].set_ylabel('MAE')
            axes[1].grid(True)
            
            # Plot validation RMSE
            axes[2].plot(history['times'], history['val_rmse'], 'g-')
            axes[2].set_title('Validation RMSE')
            axes[2].set_xlabel('Time (s)')
            axes[2].set_ylabel('RMSE')
            axes[2].grid(True)
            
            # Plot validation MAPE and NMAE
            axes[3].plot(history['times'], history['val_mape'], 'c-', label='MAPE')
            axes[3].plot(history['times'], history['val_nmae'], 'm-', label='NMAE')
            axes[3].set_title('Validation MAPE and NMAE')
            axes[3].set_xlabel('Time (s)')
            axes[3].set_ylabel('Error')
            axes[3].legend()
            axes[3].grid(True)
            
            # Mark best model if available
            if 'best_iteration' in history:
                best_idx = history['best_iteration']
                best_time = history['times'][best_idx]
                for i, ax in enumerate(axes):
                    if i == 0:
                        # Mark on loss plot
                        ax.axvline(best_time, color='k', linestyle='--', alpha=0.5)
                        ax.plot(best_time, history['losses'][best_idx], 'ko')
                    else:
                        # Mark on validation plots
                        ax.axvline(best_time, color='k', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.show()

    ################################################################################
    # Predictions ##################################################################
    ################################################################################

    def _to_kernel_format(self, X, Y=None):
        """
        Return the data vectors in the format used by the kernels. If Y is not passed, than only X data is returned.

        Returns:
            numpy.ndarray: X data of shape (data_points,input_dims). If the kernel is multi output, an additional input dimension is prepended with the channel indices.
            numpy.ndarray: Y data of shape (data_points,1).
            numpy.ndarray: Original but normalized X data. Only if no Y is passed.
        """
        x = np.concatenate(X, axis=0)
        if self.is_multioutput:
            chan = [j * np.ones(len(X[j])) for j in range(len(X))]
            chan = np.concatenate(chan).reshape(-1, 1)
            x = np.concatenate([chan, x], axis=1)
        if Y is None:
            return x

        Y = list(Y) # shallow copy
        for j, channel_y in enumerate(Y):
            Y[j] = self.dataset[j].Y_transformer.forward(Y[j], X[j])
        y = np.concatenate(Y, axis=0).reshape(-1, 1)
        return x, y

    def predict(self, X=None, ci=None, sigma=2, n=10000, transformed=False):
        """
        Predict using the prediction range of the data set and save the prediction in that data set. Otherwise, if `X` is passed, use that as the prediction range and return the prediction instead of saving it.

        Args:
            X (list, dict): Array of shape (data_points,), (data_points,input_dims), or [(data_points,)] * input_dims per channel with prediction X values. If a dictionary is passed, the index is the channel index or name.
            ci (float,list of float): Confidence interval as a percentage or the two quantile limits [lower, upper] in the range of [0,1].
            sigma (float): Number of standard deviations of the confidence interval. For non-Gaussian likelihoods this is converted to confidence interval percentages using the standard normal distribution.
            n (int): Number of samples used from distribution to estimate quantile.
            transformed (boolean): Return transformed data as used for training.

        Returns:
            numpy.ndarray: X prediction of shape (data_points,input_dims) for each channel.
            numpy.ndarray: Y mean prediction of shape (data_points,) for each channel.
            numpy.ndarray: Y lower prediction of uncertainty interval of shape (data_points,) for each channel.
            numpy.ndarray: Y upper prediction of uncertainty interval of shape (data_points,) for each channel.

        Examples:
            >>> model.predict(X)
        """
        if X is None:
            X = self.dataset.get_prediction_data()
        else:
            X = self.dataset._format_X(X)
        x = self._to_kernel_format(X)

        if isinstance(ci, float):
            ci = (1.0-ci)/2.0
            ci = [ci, 1.0-ci]
        if ci is not None:
            ci = [max(0.0, ci[0]), min(1.0, ci[1])]

        mu, lower, upper = self.gpr.predict_y(x, ci, sigma=sigma, n=n)
        mu = mu.cpu().numpy()
        lower = lower.cpu().numpy()
        upper = upper.cpu().numpy()

        i = 0
        Mu = []
        Lower = []
        Upper = []
        for j in range(self.dataset.get_output_dims()):
            N = X[j].shape[0]
            Mu.append(np.squeeze(mu[i:i+N]))
            Lower.append(np.squeeze(lower[i:i+N]))
            Upper.append(np.squeeze(upper[i:i+N]))
            i += N

        if not transformed:
            for j in range(self.dataset.get_output_dims()):
                Mu[j] = self.dataset[j].Y_transformer.backward(Mu[j], X[j])
                Lower[j] = self.dataset[j].Y_transformer.backward(Lower[j], X[j])
                Upper[j] = self.dataset[j].Y_transformer.backward(Upper[j], X[j])

        if len(self.dataset) == 1:
            return X[0], Mu[0], Lower[0], Upper[0]
        return X, Mu, Lower, Upper


    # def predict_exact(self, t):
    #     """
    #     Predict the exact predictive mean and the predictive variance to calculate the confidence intervals.

    #     """
    #     with torch.no_grad():
    #         def create_index_based_noise_matrix(X, noise_values):
    #             """
    #             Create a diagonal matrix based on indices in X.
                
    #             Args:
    #                 X: Tensor of shape L×D where the first dimension contains indices
    #                 noise_values: Tensor of noise parameters to use for each index
                
    #             Returns:
    #                 An L×L diagonal matrix where diagonal elements are set based on indices in X
    #             """
    #             # Get the indices from X (first dimension)
    #             indices = X[:, 0].long()
                
    #             # Get total size L
    #             L = X.shape[0]
                
    #             # Create the diagonal values by mapping indices to noise values
                
    #             diagonal_values = torch.zeros(L, dtype=dtype, device=X.device)
                
    #             for i in range(L):
    #                 idx = indices[i].item()
    #                 diagonal_values[i] = noise_values[idx]
                
    #             # Create the diagonal matrix
    #             diagonal_matrix = torch.diag(diagonal_values)
                
    #             return diagonal_matrix
    #         def convert_to_numpy(data):
    #             """
    #             Recursively convert PyTorch tensors to NumPy arrays, handling various data structures.
                
    #             Args:
    #                 data: The data structure containing PyTorch tensors (can be a tensor, list, dict, etc.)
                
    #             Returns:
    #                 The same data structure with all PyTorch tensors converted to NumPy arrays.
    #             """
    #             if isinstance(data, torch.Tensor):
    #                 # Move to CPU if necessary and convert to NumPy array
    #                 return data.cpu().numpy() if data.is_cuda else data.numpy()
    #             elif isinstance(data, list):
    #                 # Recursively convert each element in the list
    #                 return [convert_to_numpy(item) for item in data]
    #             elif isinstance(data, dict):
    #                 # Recursively convert each value in the dictionary
    #                 return {key: convert_to_numpy(value) for key, value in data.items()}
    #             else:
    #                 # If it's not a tensor, list, or dict, return as is
    #                 return data

    #         # # Check if t is a 2D tensor
    #         # if t.ndim != 2:
    #         #     raise ValueError("t must be a 2D tensor")


    #         device = self.gpr.X.device
    #         dtype = self.gpr.X.dtype
    #         if not isinstance(t, torch.Tensor):
    #             t = torch.tensor(t, dtype=dtype, device=device)
    #         if t.dim() == 1:
    #             t = t.unsqueeze(1)  # Preserves dtype and device
    #         if not isinstance(t, torch.Tensor):
    #             t = torch.tensor(t, dtype=torch.float)
    #             # Handle 1D input for X by converting it to a 2D column
    #         if t.dim() == 1:
    #             t = t.unsqueeze(1)  # Convert to shape [L, 1]
    #         output_dims = self.dataset.get_output_dims()
    #         N_t = t.shape[0]  # Number of test points (n'V)
    #         X_train = self.gpr.X  # NV * (D+1)

    #         x_new = torch.cat([t] * output_dims, dim=0)
    #         #channel_ids = torch.cat([torch.full((N_t,), i, dtype=torch.double) for i in range(output_dims)], dim=0).unsqueeze(1)
    #         channel_ids = torch.cat([torch.full((N_t,), i, dtype=dtype, device=device) for i in range(output_dims)], dim=0).unsqueeze(1) #device and dtype consistent
    #         X_test = torch.cat([channel_ids, x_new], dim=1)  # shape: (N, 1+D)
            
    #         y_train = self.gpr.y  # NV

    #         # Construct K_star which is K(X*,X)
    #         K_star = self.gpr.kernel(X_test, X_train)  # n'V * NV
    #         K_full = self.gpr.kernel(X_train, X_train)  # NV * NV
    #         K_star_star = self.gpr.kernel(X_test, X_test)  # n'V * n'V
    #         K_ff = K_full + create_index_based_noise_matrix(self.gpr.X, self.gpr.likelihood.scale().square())

    #         L = torch.linalg.cholesky(K_ff)  # NV * NV
    #         alpha = torch.cholesky_solve(y_train, L)  # NV * 1
    #         mu = torch.matmul(K_star, alpha)  # n'V * 1
    #         v = torch.linalg.solve(L, K_star.T)  # NV * n'V
            
    #         pred_var = K_star_star - torch.matmul(v.T, v)  # n'V * n'V
    #         #print(f'pred_var_shape: {pred_var.shape}')
    #         pred_var_diag = torch.diag(pred_var)
    #         #print(f'pred_var_diag_shape: {pred_var_diag.shape}')
    #         mu = torch.matmul(K_star, alpha).squeeze(dim=1)
    #         #print(f'mu_shape: {mu.shape}')
    #         lower = mu - 2 * torch.sqrt(torch.clamp(pred_var_diag, min=0.0))  # n'V
    #         upper = mu + 2 * torch.sqrt(torch.clamp(pred_var_diag, min=0.0))  # n'V
    #         #print(f'lower_shape: {lower.shape}')

    #         # Splitting into output_dims parts
    #         n_total = mu.shape[0]  # Total number of test points (n'V)
    #         n_per_channel = n_total // output_dims  # Number of points per channel

    #         # Split each tensor into output_dims parts
    #         mu_parts = torch.split(mu, n_per_channel, dim=0)  # List of output_dims tensors
    #         lower_parts = torch.split(lower, n_per_channel, dim=0)
    #         upper_parts = torch.split(upper, n_per_channel, dim=0)

    #         return convert_to_numpy(mu_parts), convert_to_numpy(lower_parts), convert_to_numpy(upper_parts)
    def predict_exact(self, t):
        """
        Predict the exact predictive mean and the predictive variance to calculate the confidence intervals.
        """
        with torch.no_grad():
            def create_index_based_noise_matrix(X, noise_values):
                """
                Create a diagonal matrix based on indices in X.
                
                Args:
                    X: Tensor of shape L×D where the first dimension contains indices
                    noise_values: Tensor of noise parameters to use for each index
                
                Returns:
                    An L×L diagonal matrix where diagonal elements are set based on indices in X
                """
                indices = X[:, 0].long()
                diagonal_values = noise_values[indices]  # Vectorized for efficiency
                return torch.diag(diagonal_values)

            def convert_to_numpy(data):
                """
                Recursively convert PyTorch tensors to NumPy arrays, handling various data structures.
                
                Args:
                    data: The data structure containing PyTorch tensors (can be a tensor, list, tuple, dict, etc.)
                
                Returns:
                    The same data structure with all PyTorch tensors converted to NumPy arrays.
                """
                if isinstance(data, torch.Tensor):
                    # Move to CPU if necessary and convert to NumPy array
                    return data.cpu().numpy() if data.is_cuda else data.numpy()
                elif isinstance(data, (list, tuple)):
                    # Recursively convert each element in lists or tuples
                    return [convert_to_numpy(item) for item in data]
                elif isinstance(data, dict):
                    # Recursively convert each value in the dictionary
                    return {key: convert_to_numpy(value) for key, value in data.items()}
                else:
                    # If it's not a tensor, list, tuple, or dict, return as is
                    return data

            # Set device and dtype from training data
            device = self.gpr.X.device
            dtype = self.gpr.X.dtype

            # Ensure t is a 2D tensor with correct dtype and device
            if not isinstance(t, torch.Tensor):
                t = torch.tensor(t, dtype=dtype, device=device)
            else:
                t = t.to(dtype=dtype, device=device)
            if t.dim() == 1:
                t = t.unsqueeze(1)  # Convert to shape [L, 1]

            output_dims = self.dataset.get_output_dims()
            N_t = t.shape[0]  # Number of test points
            X_train = self.gpr.X  # Training inputs
            y_train = self.gpr.y  # Training targets

            # Construct test inputs
            x_new = torch.cat([t] * output_dims, dim=0)
            channel_ids = torch.cat([torch.full((N_t,), i, dtype=dtype, device=device) for i in range(output_dims)], dim=0).unsqueeze(1)
            X_test = torch.cat([channel_ids, x_new], dim=1)  # Shape: [n'V, D+1]

            # Compute kernel matrices
            K_star = self.gpr.kernel(X_test, X_train)  # [n'V, NV]
            K_full = self.gpr.kernel(X_train, X_train)  # [NV, NV]
            K_star_star = self.gpr.kernel(X_test, X_test)  # [n'V, n'V]
            K_ff = K_full + create_index_based_noise_matrix(self.gpr.X, self.gpr.likelihood.scale().square())
            #eig = torch.linalg.eigvalsh(K_ff)  # Compute eigenvalues
            #print('observation noise:', create_index_based_noise_matrix(X_test, self.gpr.likelihood.scale().square()))
            #print(f'minimum eigenvalue: {torch.min(eig)}')
            # Compute predictive mean and variance
            L = torch.linalg.cholesky(K_ff)  # [NV, NV]
            #print('L.shape',L.shape)
            #print('y_shape',y_train.shape)
            alpha = torch.cholesky_solve(y_train, L).squeeze(1)  # [NV]
            mu = torch.matmul(K_star, alpha)  # [n'V]
            v = torch.linalg.solve(L, K_star.T)  # [NV, n'V]
            pred_var = K_star_star - torch.matmul(v.T, v)  # [n'V, n'V]
            #pred_var_diag = torch.diag(pred_var) # [n'V]
            pred_var_diag = torch.diag(pred_var) + torch.diag(create_index_based_noise_matrix(X_test, self.gpr.likelihood.scale().square()))
            #print(f"var>0:{(torch.diag(pred_var)>=0).all()}","noise>0:",(create_index_based_noise_matrix(X_test, self.gpr.likelihood.scale().square())>=0).all())
            #print(f"noise version larger{(pred_var_diag_2-pred_var_diag_1>=0).all()}")
            # Compute confidence intervals
            lower = mu - 2 * torch.sqrt(torch.clamp(pred_var_diag, min=0.0))  # [n'V]
            upper = mu + 2 * torch.sqrt(torch.clamp(pred_var_diag, min=0.0))  # [n'V]

            # Split into parts per output channel
            n_total = mu.shape[0]
            n_per_channel = n_total // output_dims
            mu_parts = torch.split(mu, n_per_channel, dim=0)  # Tuple of tensors
            lower_parts = torch.split(lower, n_per_channel, dim=0)
            upper_parts = torch.split(upper, n_per_channel, dim=0)

            # Convert to NumPy arrays, handling GPU tensors
            return convert_to_numpy(mu_parts), convert_to_numpy(lower_parts), convert_to_numpy(upper_parts)
    
    def NLPD_calculation(self, X_star=None, Y_true=None):
        """
        Calculate the Negative Log Predictive Density (NLPD) using exact GP predictions.
        
        Args:
            X_star (list): List of test input arrays for each channel, each of shape (n_test_points, input_dims).
            Y_true (list): List of true output arrays for each channel, each of shape (n_test_points,).
        
        Returns:
            float: The average NLPD across all test points.
            dict: Dictionary containing detailed NLPD information per channel.
        """
        if X_star is None or Y_true is None:
            raise ValueError("Both X_star and Y_true must be provided")

        with torch.no_grad():
            def create_index_based_noise_matrix(X, noise_values):
                """
                Create a diagonal matrix based on indices in X.
                
                Args:
                    X: Tensor of shape L×D where the first dimension contains indices
                    noise_values: Tensor of noise parameters to use for each index
                
                Returns:
                    An L×L diagonal matrix where diagonal elements are set based on indices in X
                """
                indices = X[:, 0].long()
                diagonal_values = noise_values[indices]  # Vectorized for efficiency
                return torch.diag(diagonal_values)

            # Set device and dtype from training data
            device = self.gpr.X.device
            dtype = self.gpr.X.dtype
            
            # Get output dimensions
            output_dims = self.dataset.get_output_dims()
            
            # Convert X_star to proper format
            # Ensure X_star is a list of arrays/tensors
            if not isinstance(X_star, list):
                X_star = [X_star]
            if not isinstance(Y_true, list):
                Y_true = [Y_true]
                
            if len(X_star) != output_dims or len(Y_true) != output_dims:
                raise ValueError(f"X_star and Y_true must have {output_dims} channels")
            
            # Convert each channel's X_star to tensor and ensure proper shape
            X_star_tensors = []
            Y_true_tensors = []
            N_star_list = []
            
            for j in range(output_dims):
                # Convert X_star[j] to tensor
                x_j = X_star[j]
                if not isinstance(x_j, torch.Tensor):
                    x_j = torch.tensor(x_j, dtype=dtype, device=device)
                else:
                    x_j = x_j.to(dtype=dtype, device=device)
                if x_j.dim() == 1:
                    x_j = x_j.unsqueeze(1)  # Convert to shape [n, 1]
                
                X_star_tensors.append(x_j)
                N_star_list.append(x_j.shape[0])
                
                # Convert Y_true[j] to tensor
                y_j = Y_true[j]
                if not isinstance(y_j, torch.Tensor):
                    y_j = torch.tensor(y_j, dtype=dtype, device=device)
                else:
                    y_j = y_j.to(dtype=dtype, device=device)
                if y_j.dim() == 1:
                    y_j = y_j.unsqueeze(1)  # Convert to shape [n, 1]
                
                Y_true_tensors.append(y_j)
            
            # Construct X_star in the format: [channel_id, x_value]
            # Shape: [N_star_total, D+1] where N_star_total = sum of all test points across channels
            x_star_concat = torch.cat(X_star_tensors, dim=0)  # Concatenate all x values
            channel_ids = torch.cat([
                torch.full((N_star_list[j],), j, dtype=dtype, device=device) 
                for j in range(output_dims)
            ], dim=0).unsqueeze(1)
            X_star_formatted = torch.cat([channel_ids, x_star_concat], dim=1)  # Shape: [N_star_total, D+1]
            
            # Construct Y_true in the same format
            Y_true_formatted = torch.cat(Y_true_tensors, dim=0)  # Shape: [N_star_total, 1]
            
            # Get training data
            X_train = self.gpr.X  # Shape: [N_train, D+1]
            y_train = self.gpr.y  # Shape: [N_train, 1]
            
            print(f"X_star_formatted shape: {X_star_formatted.shape}")
            print(f"Y_true_formatted shape: {Y_true_formatted.shape}")
            print(f"X_train shape: {X_train.shape}")
            print(f"y_train shape: {y_train.shape}")
            
            # Compute kernel matrices
            K_star = self.gpr.kernel(X_star_formatted, X_train)  # K(X*, X_train): [N_star_total, N_train]
            K_star_star = self.gpr.kernel(X_star_formatted, X_star_formatted)  # K(X*, X*): [N_star_total, N_star_total]
            K_full = self.gpr.kernel(X_train, X_train)  # K(X_train, X_train): [N_train, N_train]
            
            # Add observation noise to K_full
            K_ff = K_full + create_index_based_noise_matrix(X_train, self.gpr.likelihood.scale().square())
            
            print(f"K_star shape: {K_star.shape}")
            print(f"K_star_star shape: {K_star_star.shape}")
            print(f"K_ff shape: {K_ff.shape}")
            
            # Compute predictive mean: mu = K_star @ K_ff^{-1} @ y_train
            L = torch.linalg.cholesky(K_ff)  # Cholesky decomposition: [N_train, N_train]
            alpha = torch.cholesky_solve(y_train, L).squeeze(1)  # [N_train]
            mu = torch.matmul(K_star, alpha)  # Predictive mean: [N_star_total]
            
            # Compute predictive covariance: var = K_star_star - K_star @ K_ff^{-1} @ K_star^T
            v = torch.linalg.solve(L, K_star.T)  # [N_train, N_star_total]
            pred_cov = K_star_star - torch.matmul(v.T, v)  # [N_star_total, N_star_total]
            
            # Get predictive variance (diagonal of covariance + observation noise)
            pred_var_diag = torch.diag(pred_cov) + torch.diag(
                create_index_based_noise_matrix(X_star_formatted, self.gpr.likelihood.scale().square())
            )  # [N_star_total]
            
            print(f"mu shape: {mu.shape}")
            print(f"pred_var_diag shape: {pred_var_diag.shape}")
            print(f"pred_var_diag min/max: {pred_var_diag.min():.6f} / {pred_var_diag.max():.6f}")
            
            # Ensure positive variance
            epsilon = 1e-6
            pred_var_diag = torch.clamp(pred_var_diag, min=epsilon)
            
            # Flatten Y_true for NLPD calculation
            Y_true_flat = Y_true_formatted.squeeze(1)  # [N_star_total]
            
            # Calculate NLPD: 0.5 * log(2π) + 0.5 * log(σ²) + 0.5 * (y - μ)² / σ²
            log_2pi = np.log(2 * np.pi)
            nlpd_per_point = 0.5 * log_2pi + 0.5 * torch.log(pred_var_diag) + \
                            0.5 * ((Y_true_flat - mu) ** 2) / pred_var_diag
            
            # Calculate average NLPD
            nlpd_total = torch.mean(nlpd_per_point).item()
            
            # Calculate NLPD per channel
            nlpd_per_channel = {}
            start_idx = 0
            for j in range(output_dims):
                n_j = N_star_list[j]
                end_idx = start_idx + n_j
                nlpd_j = torch.mean(nlpd_per_point[start_idx:end_idx]).item()
                nlpd_per_channel[f'channel_{j}'] = nlpd_j
                start_idx = end_idx
            
            print(f"\nNLPD Results:")
            print(f"Average NLPD: {nlpd_total:.6f}")
            for channel, nlpd_val in nlpd_per_channel.items():
                print(f"  {channel}: {nlpd_val:.6f}")
            
            return nlpd_total, nlpd_per_channel
    def K(self, X1, X2=None):
        """
        Evaluate the kernel at K(X1,X2).

        Args:
            X1 (list, dict): Array of shape (data_points,), (data_points,input_dims), or [(data_points,)] * input_dims per channel with prediction X values. If a dictionary is passed, the index is the channel index or name.
            X2 (list, dict): Same as X1 if None.

        Returns:
            numpy.ndarray: kernel evaluated at X1 and X2 of shape (data_points1,data_points2).

        Examples:
            >>> channel0 = np.array(['1987-05-20', '1987-05-21'])
            >>> channel1 = np.array([[2.5, 534.6], [3.5, 898.22], [4.5, 566.98]])
            >>> model.K([channel0,channel1])
        """
        X1 = self.dataset._format_X(X1)
        x1 = self._to_kernel_format(X1)
        if X2 is None:
            K = self.gpr.K(x1)
        else:
            X2 = self.dataset._format_X(X2)
            x2 = self._to_kernel_format(X2)
            K = self.gpr.K(x1, x2)
        return K.cpu().numpy()

    def sample(self, X=None, n=None, prior=False, transformed=False):
        """
        Sample n times from the kernel at input X .

        Args:
            X (list, dict): Array of shape (data_points,), (data_points,input_dims), or [(data_points,)] * input_dims per channel with prediction X values. If a dictionary is passed, the index is the channel index or name.
            n (int): Number of samples.
            prior (boolean): Sample from prior instead of posterior.
            transformed (boolean): Return transformed data as used for training.

        Returns:
            numpy.ndarray,list: samples for each channel of shape (data_points,n) or (data_points,). Returns a list when there is more than one channel.

        Examples:
            >>> model.sample(n=10)
        """
        if X is None:
            X = self.dataset.get_prediction_data()
        else:
            X = self.dataset._format_X(X)
        x = self._to_kernel_format(X)
        samples = self.gpr.sample_y(Z=x, n=n)
        samples = samples.cpu().numpy()

        i = 0
        Samples = []
        for j in range(self.dataset.get_output_dims()):
            N = X[j].shape[0]
            if n is None:
                sample = np.squeeze(samples[i:i+N])
                if not transformed:
                    sample = self.dataset[j].Y_transformer.backward(sample, X[j])
                Samples.append(sample)
            else:
                sample = samples[i:i+N,:]
                for k in range(n):
                    if not transformed:
                        sample[:,k] = self.dataset[j].Y_transformer.backward(sample[:,k], X[j])
                Samples.append(sample)
            i += N
        if self.dataset.get_output_dims() == 1:
            return Samples[0]
        return Samples

    def plot_losses(self, title=None, figsize=(12,4), legend=True, errors=True, log=False):
        """
        Plot the losses and errors during training. In order to display the errors, make sure to set the error parameter when training.

        Args:
            title (str): Figure title.
            figsize (tuple): Figure size.
            legend (boolean): Show the legend.
            errors (boolean): Show the errors.
            log (boolean): Show in log scale.

        Returns:
            figure: Matplotlib figure.
            axis: Matplotlib axis.
        """
        if self.iters == 0:
            raise Exception("must be trained in order to plot the losses")

        fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
        x = np.arange(0,self.iters+1)
        ax.set_xlim(0, self.iters)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        if log:
            ax.set_yscale('log')

        ax.plot(x, self.losses, c='k', ls='-')

        legends = []
        legends.append(plt.Line2D([0], [0], ls='-', color='k', label='Loss'))
        if errors and x.shape[0] == self.errors.shape[0]:
            ax2 = ax.twinx()
            ax2.plot(x, self.errors, c='k', ls='-.')
            ax2.set_ylabel('Error')
            ax2.set_ylim(0.0, None)
            legends.append(plt.Line2D([0], [0], ls='-.', color='k', label='Error'))
            if log:
                ax2.set_yscale('log')

        if title is not None:
            fig.suptitle(title, fontsize=18)

        if legend:
            ax.legend(handles=legends)
        return fig, ax

    def plot_prediction(self, X=None, title=None, figsize=None, legend=True, errorbars=True, ci=None, sigma=2, n=10000, transformed=False):
        """
        Plot the data including removed observations, latent function, and predictions of this model for each channel.

        Args:
            X (list, dict): Array of shape (data_points,), (data_points,input_dims), or [(data_points,)] * input_dims per channel with prediction X values. If a dictionary is passed, the index is the channel index or name.
            title (str): Set the title of the plot.
            figsize (tuple): Set the figure size.
            legend (boolean): Disable legend.
            errorbars (boolean): Plot data error bars if available.
            ci (float,list of float): Confidence interval as a percentage or the two quantile limits [lower, upper] in the range of [0,1].
            sigma (float): Number of standard deviations to display upwards and downwards.
            n (int): Number of samples used from distribution to estimate quantile.
            transformed (boolean): Display transformed Y data as used for training.

        Returns:
            matplotlib.figure.Figure: The figure.
            list of matplotlib.axes.Axes: List of axes.

        Examples:
            >>> fig, axes = dataset.plot(title='Title')
        """
        X, Mu, Lower, Upper = self.predict(X, ci=ci, sigma=sigma, n=n, transformed=transformed)
        if len(self.dataset) == 1:
            X = [X]
            Mu = [Mu]
            Lower = [Lower]
            Upper = [Upper]

        if figsize is None:
            figsize = (12,4*len(self.dataset))

        fig, ax = plt.subplots(len(self.dataset), 1, figsize=figsize, squeeze=False, constrained_layout=True)
        for j, data in enumerate(self.dataset):
            # TODO: ability to plot conditional or marginal distribution to reduce input dims
            if data.get_input_dims() > 2:
                raise ValueError("cannot plot more than two input dimensions")
            if data.get_input_dims() == 2:
                raise NotImplementedError("two dimensional input data not yet implemented") # TODO

            legends = []
            if errorbars and data.Y_err is not None:
                x, y = data.get_train_data(transformed=transformed)
                yl = data.Y[data.mask] - data.Y_err[data.mask]
                yu = data.Y[data.mask] + data.Y_err[data.mask]
                if transformed:
                    yl = data.Y_transformer.forward(yl, x)
                    yu = data.Y_transformer.forward(yu, x)
                x = x.astype(data.X_dtypes[0])
                ax[j,0].errorbar(x, y, [y-yl, yu-y], elinewidth=1.5, ecolor='lightgray', capsize=0, ls='', marker='')

            # prediction
            idx = np.argsort(X[j][:,0])
            x = X[j][idx,0].astype(data.X_dtypes[0])
            ax[j,0].plot(x, Mu[j][idx], ls=':', color='blue', lw=2)
            if not np.all(Lower[j][idx] == Mu[j][idx]) and not np.all(Upper[j][idx] == Mu[j][idx]):
                ax[j,0].fill_between(x, Lower[j][idx], Upper[j][idx], color='blue', alpha=0.3)
                legends.append(patches.Rectangle(
                    (1, 1), 1, 1, fill=True, color='blue', alpha=0.3, lw=0, label='95% Error Bars'
                ))
            legends.append(plt.Line2D([0], [0], ls=':', color='blue', lw=2, label='Posterior Mean'))

            xmin = min(np.min(data.X), np.min(X[j]))
            xmax = max(np.max(data.X), np.max(X[j]))
            if data.F is not None:
                if np.issubdtype(data.X_dtypes[0], np.datetime64):
                    dt = np.timedelta64(1,data.X.get_time_unit())
                    n = int((xmax-xmin) / dt) + 1
                    x = np.arange(xmin, xmax+np.timedelta64(1,'us'), dt, dtype=data.X_dtypes[0])
                else:
                    n = len(data.X)*10
                    x = np.linspace(xmin, xmax, n)

                y = data.F(x)
                if transformed:
                    y = data.Y_transformer.forward(y, x)

                ax[j,0].plot(x, y, 'g--', lw=1)
                legends.append(plt.Line2D([0], [0], ls='--', color='g', label='Latent'))

            if data.has_test_data():
                x, y = data.get_test_data(transformed=transformed)
                x = x.astype(data.X_dtypes[0])
                ax[j,0].plot(x, y, 'r.', ms=10)
                legends.append(plt.Line2D([0], [0], ls='', color='r', marker='.', ms=10, label='Test data'))

            x, y = data.get_train_data(transformed=transformed)
            x = x.astype(data.X_dtypes[0])
            ax[j,0].plot(x, y, 'k.', ms=10)
            legends.append(plt.Line2D([0], [0], ls='', color='k', marker='.', ms=10, label='Train data'))

            if 0 < len(data.removed_ranges[0]):
                for removed_range in data.removed_ranges[0]:
                    x0 = removed_range[0].astype(data.X_dtypes[0])
                    x1 = removed_range[1].astype(data.X_dtypes[0])
                    y0 = ax[j,0].get_ylim()[0]
                    y1 = ax[j,0].get_ylim()[1]
                    ax[j,0].add_patch(patches.Rectangle(
                        (x0, y0), x1-x0, y1-y0, fill=True, color='xkcd:strawberry', alpha=0.4, lw=0,
                    ))
                legends.insert(0, patches.Rectangle(
                    (1, 1), 1, 1, fill=True, color='xkcd:strawberry', alpha=0.4, lw=0, label='Removed Ranges'
                ))

            xmin = xmin.astype(data.X_dtypes[0])
            xmax = xmax.astype(data.X_dtypes[0])
            ax[j,0].set_xlim(xmin-(xmax-xmin)*0.001, xmax+(xmax-xmin)*0.001)
            ax[j,0].set_xlabel(data.X_labels[0])
            ax[j,0].set_ylabel(data.Y_label)
            ax[j,0].set_title(data.name if title is None else title, fontsize=14)

            if legend:
                ax[j,0].legend(handles=legends[::-1])
        return fig, ax

    # def plot_gram(self, start=None, end=None, n=31, title=None, figsize=(12,12)):
    #     """
    #     Plot the gram matrix of associated kernel.

    #     Args:
    #         start (float, list, array): Interval minimum.
    #         end (float, list, array): Interval maximum.
    #         n (int): Number of points per channel.
    #         title (str): Figure title.
    #         figsize (tuple): Figure size.

    #     Returns:
    #         figure: Matplotlib figure.
    #         axis: Matplotlib axis.
    #     """
    #     if not all(channel.get_input_dims() == 1 for channel in self.dataset):
    #         raise ValueError("cannot plot for more than one input dimension")

    #     if start is None:
    #         start = [channel.X.min() for channel in self.dataset]
    #     if end is None:
    #         end = [channel.X.max() for channel in self.dataset]

    #     output_dims = len(self.dataset)
    #     if not isinstance(start, (list, np.ndarray)):
    #         start = [start] * output_dims
    #     if not isinstance(end, (list, np.ndarray)):
    #         end = [end] * output_dims

    #     X = np.zeros((output_dims*n, 2))
    #     X[:,0] = np.repeat(np.arange(output_dims), n)
    #     for j in range(output_dims):
    #         if n== 1:
    #             X[j*n:(j+1)*n,1] = np.array((start[j]+end[j])/2.0)
    #         else:
    #             X[j*n:(j+1)*n,1] = np.linspace(start[j], end[j], n)
    #     k = self.gpr.K(X).cpu().numpy()
            
    #     fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
    #     if title is not None:
    #         fig.suptitle(title, fontsize=18)

    #     color_range = np.abs(k).max()
    #     norm = matplotlib.colors.Normalize(vmin=-color_range, vmax=color_range)
    #     im = ax.matshow(k, cmap='coolwarm', norm=norm)

    #     divider = make_axes_locatable(ax)
    #     cax = divider.append_axes("right", size="5%", pad=0.3)
    #     fig.colorbar(im, cax=cax)

    #     # Major ticks every 20, minor ticks every 5
    #     major_ticks = np.arange(-0.5, output_dims*n, n)
    #     minor_ticks = np.arange(-0.5, output_dims*n, 2)

    #     ax.set_xticks(major_ticks)
    #     ax.set_yticks(major_ticks)
    #     ax.grid(which='major', lw=1.5, c='k')
    #     ax.set_xticklabels([])
    #     ax.set_yticklabels([])
    #     ax.tick_params(axis='both', which='both', length=0)
    #     return fig, ax
    
    def plot_gram(self, start=None, end=None, n=31, title=None, figsize=(12,12), save_path=None, psd_check=False):
        """
        Plot the gram matrix of associated kernel and optionally save the figure.

        Args:
            start (float, list, array): Interval minimum.
            end (float, list, array): Interval maximum.
            n (int): Number of points per channel.
            title (str): Figure title.
            figsize (tuple): Figure size.
            save_path (str, optional): Path to save the figure (e.g., 'gram_plot.png'). If None, the figure is not saved.

        Returns:
            figure: Matplotlib figure.
            axis: Matplotlib axis.
        """
        if not all(channel.get_input_dims() == 1 for channel in self.dataset):
            raise ValueError("cannot plot for more than one input dimension")

        if start is None:
            start = [channel.X.min() for channel in self.dataset]
        if end is None:
            end = [channel.X.max() for channel in self.dataset]

        output_dims = len(self.dataset)
        if not isinstance(start, (list, np.ndarray)):
            start = [start] * output_dims
        if not isinstance(end, (list, np.ndarray)):
            end = [end] * output_dims

        X = np.zeros((output_dims*n, 2))
        X[:,0] = np.repeat(np.arange(output_dims), n)
        for j in range(output_dims):
            if n == 1:
                X[j*n:(j+1)*n,1] = np.array((start[j]+end[j])/2.0)
            else:
                X[j*n:(j+1)*n,1] = np.linspace(start[j], end[j], n)
        k = self.gpr.K(X).cpu().numpy()
        print(f'Gram matrix: {k}')
        eigenvalues = None
        if psd_check:
            eigenvalues, eigenvectors = np.linalg.eig(k)
            
            print(f'eigenvalues: {eigenvalues}')

        fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
        if title is not None:
            fig.suptitle(title, fontsize=18)

        color_range = np.abs(k).max()
        norm = matplotlib.colors.Normalize(vmin=-color_range, vmax=color_range)
        im = ax.matshow(k, cmap='coolwarm', norm=norm)

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.3)
        fig.colorbar(im, cax=cax)

        # Major ticks every n, minor ticks every 2
        major_ticks = np.arange(-0.5, output_dims*n, n)
        minor_ticks = np.arange(-0.5, output_dims*n, 2)

        ax.set_xticks(major_ticks)
        ax.set_yticks(major_ticks)
        ax.grid(which='major', lw=1.5, c='k')
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(axis='both', which='both', length=0)

        # Save the plot if a save_path is provided
        if save_path is not None:
            import os
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path)

        return fig, ax, k, eigenvalues

    def plot_kernel(self, dist=None, n=101, title=None, figsize=(12,12)):
        """
        Plot the kernel matrix at a range of data point distances for each channel for stationary kernels.

        Args:
            dist (list): Maximum distance for every channel.
            n (int): Number of points per channel.
            title (str): Figure title.
            figsize (tuple): Figure size.

        Returns:
            figure: Matplotlib figure.
            axis: Matplotlib axis.
        """
        if not all(channel.get_input_dims() == 1 for channel in self.dataset):
            raise ValueError("cannot plot for more than one input dimension")

        if dist is None:
            dist = [(channel.X.max()-channel.X.min())/4.0 for channel in self.dataset]

        output_dims = len(self.dataset)
        if not isinstance(dist, (list, np.ndarray)):
            dist = [dist] * output_dims

        fig, ax = plt.subplots(output_dims, output_dims, figsize=figsize, constrained_layout=True, squeeze=False, sharex=True)
        if title is not None:
            fig.suptitle(title, fontsize=18)

        channel = np.ones((n,1))
        for j in range(output_dims):
            tau = np.linspace(-dist[j], dist[j], num=n).reshape(-1,1)
            X1 = np.array([[j,0.0]])
            for i in range(output_dims):
                if j < i:
                    ax[j,i].set_axis_off()
                    continue

                X0 = np.concatenate((i*channel,tau), axis=1)
                k = self.gpr.K(X0,X1).cpu().numpy()
                ax[j,i].plot(tau, k, color='k')
                ax[j,i].set_yticks([])
        return fig, ax
    
    def plot_correlation(self, title=None, figsize=(12,12), save_path=None):
        """
        Plot the correlation matrix between each channel and optionally save the figure.

        Args:
            title (str): Figure title.
            figsize (tuple): Figure size.
            save_path (str, optional): Path to save the figure (e.g., 'plot.png'). If None, the figure is not saved.

        Returns:
            figure: Matplotlib figure.
            axis: Matplotlib axis.
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
        if title is not None:
            fig.suptitle(title, fontsize=18)

        output_dims = len(self.dataset)
        X = np.zeros((output_dims, 2))
        X[:,0] = np.arange(output_dims)
        K = self.gpr.K(X).cpu().numpy()

        # normalise
        diag_sqrt = np.sqrt(np.diag(K))
        K /= np.outer(diag_sqrt, diag_sqrt)

        im = ax.matshow(K, cmap='coolwarm', vmin=-1.0, vmax=1.0)
        for (i, j), z in np.ndenumerate(K):
            ax.text(j, i, '{:0.3f}'.format(z), ha='center', va='center', fontsize=14,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.5, edgecolor='0.9'))

        ax.set_xticks(range(output_dims))
        ax.set_xticklabels(self.dataset.get_names(), fontsize=14)
        ax.set_yticks(range(output_dims))
        ax.set_yticklabels(self.dataset.get_names(), fontsize=14)
        ax.xaxis.set_ticks_position('top')

        # Save the plot if a save_path is provided
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path)

        return fig, ax
    
    # def infer_x(self, method='Adam', iters=500, verbose=False, plot=False, jit=None, **kwargs):
    #     """
    #     Infer the input X by treating it as a trainable parameter, optimizing with negative log marginal likelihood,
    #     and compute the RMSE between predicted and true X.

    #     Args:
    #         method (str): Optimizer to use such as 'LBFGS', 'Adam', 'Adagrad', or 'SGD'.
    #         iters (int): Number of iterations, or maximum for LBFGS.
    #         verbose (bool): Print verbose output about the optimization state.
    #         plot (bool): Plot the loss during optimization.
    #         jit (bool): Use PyTorch JIT tracing for performance (enabled by default for iters >= 1000).
    #         **kwargs (dict): Additional parameters passed to the PyTorch optimizer (e.g., lr for Adam).

    #     Returns:
    #         numpy.ndarray: Losses for all iterations.
    #         float: RMSE between predicted X and true X.
    #     """
    #     # Get training data
    #     X_true, Y = self.dataset.get_train_data()
    #     x_true, y = self._to_kernel_format(X_true, Y)  # Shape: (N_total, input_dims+1) for multi-output, (N_total, input_dims) otherwise

    #     # Initialize X as a trainable parameter
    #     x_pred = torch.tensor(x_true, dtype=torch.float64, requires_grad=True)
    #     x_param = torch.nn.Parameter(x_pred)

    #     # Rebuild GPR model with trainable X
    #     y_err = None
    #     if all(channel.Y_err is not None for channel in self.dataset):
    #         Y_err = [channel.Y_err[channel.mask] for channel in self.dataset]
    #         Y_err_lower = [self.dataset[j].Y_transformer.forward(Y[j] - Y_err[j], X_true[j]) for j in range(len(self.dataset))]
    #         Y_err_upper = [self.dataset[j].Y_transformer.forward(Y[j] + Y_err[j], X_true[j]) for j in range(len(self.dataset))]
    #         y_err_lower = np.concatenate(Y_err_lower, axis=0)
    #         y_err_upper = np.concatenate(Y_err_upper, axis=0)
    #         y_err = (y_err_upper - y_err_lower) / 2.0

    #     # Temporarily replace self.gpr with a new instance using x_param
    #     original_gpr = self.gpr
    #     #self.gpr = self.gpr.exact._build(self.gpr.kernel, x_param, y, y_err, self.gpr.mean)
    #     self.gpr = gpr.Exact(self.gpr.kernel, x_param, y, variance=variance, data_variance=data_variance, jitter=jitter, mean=self.gpr.mean)

    #     # Optimizer setup
    #     if method.lower() in ('l-bfgs', 'lbfgs', 'l-bfgs-b', 'lbfgsb'):
    #         method = 'LBFGS'
    #     elif method.lower() == 'adam':
    #         method = 'Adam'
    #     elif method.lower() == 'sgd':
    #         method = 'SGD'
    #     elif method.lower() == 'adagrad':
    #         method = 'AdaGrad'
    #     else:
    #         raise ValueError('optimizer must be LBFGS, Adam, SGD, or AdaGrad')

    #     if verbose:
    #         print('Starting X inference using', method)
    #         print('‣ Model: %s' % self.gpr.name())
    #         print('‣ Kernel: %s' % self.gpr.kernel.name())
    #         print('‣ Likelihood: %s' % self.gpr.likelihood.name())
    #         if self.gpr.mean is not None:
    #             print('‣ Mean: %s' % self.gpr.mean.name())
    #         print('‣ Channels: %d' % len(self.dataset))
    #         print('‣ Parameters: %d (including X)' % (self.num_parameters() + x_param.numel()))
    #         print('‣ Training points: %d' % self.num_training_points())
    #         print('‣ Iterations: %d' % iters)

    #     # Optimization setup
    #     times = np.zeros(iters + 1)
    #     losses = np.zeros(iters + 1)
    #     initial_time = time.time()
    #     progress_time = 0.0

    #     if jit is None:
    #         jit = iters >= 1000
    #     if jit:
    #         self.gpr.compile()
    #     else:
    #         self.gpr.compiled_forward = None

    #     iters_len = int(math.log10(iters)) + 1 if iters > 0 else 1

    #     def progress(i, loss, last=False):
    #         nonlocal progress_time
    #         elapsed_time = time.time() - initial_time
    #         write = verbose and (last or elapsed_time - progress_time >= 0.0)
    #         times[i] = elapsed_time
    #         losses[i] = loss
    #         if write:
    #             print(f"  {i:{iters_len}d}/{iters:{iters_len}d} {_format_time(elapsed_time)}  loss={loss:12g}")
    #             progress_time += 10.0 + float(int((elapsed_time - progress_time) / 10.0)) * 10.0

    #     # Combine kernel parameters and X for optimization
    #     params = list(self.gpr.parameters()) + [x_param]

    #     if method == 'LBFGS':
    #         if 'max_iter' not in kwargs:
    #             kwargs['max_iter'] = iters
    #         optimizer = torch.optim.LBFGS(params, **kwargs)  # Fixed typo: 'BETkwargs' -> 'kwargs'
    #         def closure():
    #             optimizer.zero_grad()
    #             loss = -self.gpr.log_marginal_likelihood()
    #             loss.backward()
    #             i = int(optimizer.state_dict()['state'][0]['func_evals'])
    #             progress(i, float(loss))
    #             return loss
    #         optimizer.step(closure)
    #         iters = int(optimizer.state_dict()['state'][0]['func_evals'])
    #     else:
    #         if method == 'Adam':
    #             optimizer = torch.optim.Adam(params, **kwargs)
    #         elif method == 'SGD':
    #             optimizer = torch.optim.SGD(params, **kwargs)
    #         elif method == 'AdaGrad':
    #             optimizer = torch.optim.Adagrad(params, **kwargs)
    #         for i in range(iters):
    #             optimizer.zero_grad()
    #             loss = -self.gpr.log_marginal_likelihood()
    #             loss.backward()  # Added here
    #             progress(i, float(loss))
    #             optimizer.step()
    #     progress(iters, float(-self.gpr.log_marginal_likelihood()), last=True)

    #     if verbose:
    #         elapsed_time = time.time() - initial_time
    #         print('X inference finished in %s' % _format_duration(elapsed_time))

    #     # Compute RMSE
    #     x_pred_np = x_param.detach().cpu().numpy()
    #     rmse = root_mean_squared_error(x_true, x_pred_np)
    #     if verbose:
    #         print(f'RMSE between predicted X and true X: {rmse:.6f}')

    #     # Restore original GPR model
    #     self.gpr = original_gpr

    #     # Plot losses if requested
    #     if plot:
    #         fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    #         ax.plot(range(iters + 1), losses, 'k-', label='Loss')
    #         ax.set_xlabel('Iteration')
    #         ax.set_ylabel('Negative Log Marginal Likelihood')
    #         ax.set_title('Loss during X Inference' if self.name is None else f'{self.name}: Loss during X Inference')
    #         ax.legend()
    #         plt.show()

    #     return losses, rmse

    def infer_x(self, method='Adam', iters=500, verbose=False, plot=False, jit=False, **kwargs):
        """
        Infer the input X by treating it as a trainable parameter, optimizing with negative log marginal likelihood,
        and compute the RMSE between predicted and true X.

        Args:
            method (str): Optimizer to use such as 'LBFGS', 'Adam', 'Adagrad', or 'SGD'.
            iters (int): Number of iterations, or maximum for LBFGS.
            verbose (bool): Print verbose output about the optimization state.
            plot (bool): Plot the loss during optimization.
            jit (bool): Use PyTorch JIT tracing for performance (disabled by default due to parameter compatibility).
            **kwargs (dict): Additional parameters passed to the PyTorch optimizer (e.g., lr for Adam).

        Returns:
            numpy.ndarray: Losses for all iterations.
            float: RMSE between predicted X and true X.
        """


        # Get training data
        X_true, Y = self.dataset.get_train_data()
        x_true, y = self._to_kernel_format(X_true, Y)  # Shape: (N_total, input_dims+1) for multi-output, (N_total, input_dims) otherwise

        # Initialize X as a trainable parameter
        x_tobe_pred = x_true
        x_tobe_pred[:, 1] = torch.randn(x_true.shape[0])
        x_pred = torch.tensor(x_tobe_pred, dtype=torch.float64, requires_grad=True)

        x_param = torch.nn.Parameter(x_pred)

        # Compute y_err if available
        y_err = None
        if all(channel.Y_err is not None for channel in self.dataset):
            Y_err = [channel.Y_err[channel.mask] for channel in self.dataset]
            Y_err_lower = [self.dataset[j].Y_transformer.forward(Y[j] - Y_err[j], X_true[j]) for j in range(len(self.dataset))]
            Y_err_upper = [self.dataset[j].Y_transformer.forward(Y[j] + Y_err[j], X_true[j]) for j in range(len(self.dataset))]
            y_err_lower = np.concatenate(Y_err_lower, axis=0)
            y_err_upper = np.concatenate(Y_err_upper, axis=0)
            y_err = (y_err_upper - y_err_lower) / 2.0

        # Temporarily replace self.gpr with a new instance using x_param
        original_gpr = self.gpr

        # Instantiate new GPR based on inference type
        inference_type = type(original_gpr)
        if inference_type == gpr.Exact:
            # Handle variance
            variance = getattr(original_gpr, 'variance', None)
            if variance is None:
                variance = [1.0] * (self.gpr.kernel.output_dims or 1)
            elif isinstance(variance, (float, int)):
                variance = [float(variance)] * (self.gpr.kernel.output_dims or 1)
            elif isinstance(variance, (list, np.ndarray)):
                variance = [float(v) for v in variance]
                if len(variance) != (self.gpr.kernel.output_dims or 1):
                    variance = [1.0] * (self.gpr.kernel.output_dims or 1)
            else:
                raise ValueError(f"Invalid variance type: {type(variance)}")

            # Handle data_variance
            data_variance = y_err**2 if y_err is not None else getattr(original_gpr, 'data_variance', None)
            
            # Handle jitter
            jitter = getattr(original_gpr, 'jitter', 1e-8)
            
            # Create new gpr.Exact instance
            self.gpr = gpr.Exact(self.gpr.kernel, x_param, y, variance=variance, data_variance=data_variance, jitter=jitter, mean=self.gpr.mean)
        else:
            raise NotImplementedError(f"Inference type {inference_type.__name__} not supported in infer_x")

        # Optimizer setup
        if method.lower() in ('l-bfgs', 'lbfgs', 'l-bfgs-b', 'lbfgsb'):
            method = 'LBFGS'
        elif method.lower() == 'adam':
            method = 'Adam'
        elif method.lower() == 'sgd':
            method = 'SGD'
        elif method.lower() == 'adagrad':
            method = 'AdaGrad'
        else:
            raise ValueError('optimizer must be LBFGS, Adam, SGD, or AdaGrad')

        if verbose:
            print('Starting X inference using', method)
            print('‣ Model: %s' % self.gpr.name())
            print('‣ Kernel: %s' % self.gpr.kernel.name())
            print('‣ Likelihood: %s' % self.gpr.likelihood.name())
            if self.gpr.mean is not None:
                print('‣ Mean: %s' % self.gpr.mean.name())
            print('‣ Channels: %d' % len(self.dataset))
            print('‣ Parameters: %d (including X)' % (self.num_parameters() + x_param.numel()))
            print('‣ Training points: %d' % self.num_training_points())
            print('‣ Iterations: %d' % iters)

        # Optimization setup
        times = np.zeros(iters + 1)
        losses = np.zeros(iters + 1)
        initial_time = time.time()

        # Skip JIT compilation to avoid log_prior issues
        self.gpr.compiled_forward = None

        def _format_time(seconds):
            return f"{int(seconds // 60)}m {seconds % 60:.1f}s"

        iters_len = int(math.log10(iters)) + 1 if iters > 0 else 1

        def progress(i, loss, last=False):
            elapsed_time = time.time() - initial_time
            times[i] = elapsed_time
            losses[i] = loss
            if verbose and (last or i % 100 == 0):
                print(f"  {i:{iters_len}d}/{iters:{iters_len}d} {_format_time(elapsed_time)}  loss={loss:12g}")

        # Combine kernel parameters and X for optimization
        params = list(self.gpr.parameters()) + [x_param]

        if method == 'LBFGS':
            if 'max_iter' not in kwargs:
                kwargs['max_iter'] = iters
            optimizer = torch.optim.LBFGS(params, **kwargs)
            pbar = tqdm(total=iters, desc="LBFGS Iterations", disable=not verbose)
            def closure():
                optimizer.zero_grad()
                loss = -self.gpr.log_marginal_likelihood()
                loss.backward()
                i = int(optimizer.state_dict()['state'][0]['func_evals'])
                pbar.update(1)
                progress(i, float(loss))
                return loss
            optimizer.step(closure)
            iters = int(optimizer.state_dict()['state'][0]['func_evals'])
            pbar.close()
        else:
            if method == 'Adam':
                optimizer = torch.optim.Adam(params, **kwargs)
            elif method == 'SGD':
                optimizer = torch.optim.SGD(params, **kwargs)
            elif method == 'AdaGrad':
                optimizer = torch.optim.Adagrad(params, **kwargs)
            pbar = tqdm(range(iters), desc=f"{method} Iterations", disable=not verbose)
            for i in pbar:
                optimizer.zero_grad()
                loss = -self.gpr.log_marginal_likelihood()
                loss.backward()
                progress(i, float(loss))
                optimizer.step()
            pbar.close()

        progress(iters, float(-self.gpr.log_marginal_likelihood()), last=True)

        if verbose:
            elapsed_time = time.time() - initial_time
            print('X inference finished in %s' % _format_duration(elapsed_time))

        # Compute RMSE
        x_pred_np = x_param.detach().cpu().numpy()
        print(f'shape of x_true:{x_true.shape}')
        rmse = root_mean_squared_error(x_true, x_pred_np)
        if verbose:
            print(f'RMSE between predicted X and true X: {rmse:.6f}')

        # Restore original GPR model
        self.gpr = original_gpr

        # Plot losses if requested
        if plot:
            fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
            ax.plot(range(iters + 1), losses, 'k-', label='Loss')
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Negative Log Marginal Likelihood')
            ax.set_title('Loss during X Inference' if self.name is None else f'{self.name}: Loss during X Inference')
            ax.legend()
            plt.show()

        return x_pred_np, losses, rmse



def _format_duration(s):
    if s < 60.0:
        return '%.3f seconds' % s

    s = math.floor(s)
    days = int(s/86400)
    hours = int(s%86400/3600)
    minutes = int(s%3600/60)
    seconds = int(s%60)

    duration = ''
    if 1 < days:
        duration += ' %d days' % days
    elif days == 1:
        duration += ' 1 day'
    if 1 < hours:
        duration += ' %d hours' % hours
    elif hours == 1:
        duration += ' 1 hour'
    if 1 < minutes:
        duration += ' %d minutes' % minutes
    elif minutes == 1:
        duration += ' 1 minute'
    if 1 < seconds:
        duration += ' %d seconds' % seconds
    elif seconds == 1:
        duration += ' 1 second'
    return duration[1:]

def _format_time(s):
    return "%3d:%02d:%02d" % (int(s/3600), int((s%3600)/60), int(s%60))

