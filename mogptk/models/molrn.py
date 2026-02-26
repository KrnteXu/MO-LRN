import torch
import numpy as np

from ..dataset import DataSet
from ..model import Model, Exact, logger
from ..gpr import MultiOutputLRNKernelReal, MixtureKernel, GaussianLikelihood

class MOLRN(Model):
    """
    Multi-output low-rank nonstationary kernel(MO-LRN) with Q mixture components.
    Args:
        dataset (mogptk.dataset.DataSet): `DataSet` object of data for all channels.
        P (int): Number of components.
        Q (int): Number of subcomponents.
        inference: Gaussian process inference model to use, such as `mogptk.Exact`.
        mean (mogptk.gpr.mean.Mean): The mean class.
        name (str): Name of the model.

    Atributes:
        dataset: The associated mogptk.dataset.DataSet.
        gpr: The mogptk.gpr.model.Model.

    Examples:
    >>> import numpy as np
    >>> import mogptk
    >>> 
    >>> t = np.linspace(0, 10, 100)
    >>> y1 = np.sin(0.5 * t)
    >>> y2 = 2.0 * np.sin(0.2 * t)
    >>> 
    >>> dataset = mogptk.DataSet(t, [y1, y2])
    >>> model = MOLRN(dataset, Q=2)
    >>> 
    >>> model.train()
    >>> model.predict()
    >>> dataset.plot()

    """
    def __init__(self, dataset, Q = 2, inference=Exact(), bsm = False, mean=None, name="MOLRN"):
        if not isinstance(dataset, DataSet):
            dataset = DataSet(dataset)
        
        output_dims = dataset.get_output_dims()
        input_dims = dataset.get_input_dims()[0]
        #print(f'input_dims0: {dataset.get_input_dims()[0]}, input_dims1: {dataset.get_input_dims()[1]}')
        #print(f'input_dims: {input_dims}, output_dims: {output_dims}')
        for input_dim in dataset.get_input_dims()[1:]:
            if input_dim != input_dims:
                raise ValueError("input dimensions for all channels must match")

        spectral = MultiOutputLRNKernelReal(output_dims=output_dims, input_dims=input_dims, bsm = bsm)
        kernel = MixtureKernel(kernel = spectral, Q=Q)  # TODO: P>1 not supported

        for q in range(Q):
            kernel[q].mu1.assign(torch.rand(output_dims, input_dims))
            kernel[q].mu2.assign(torch.rand(output_dims, input_dims))
            kernel[q].sigma1.assign(torch.ones(output_dims, input_dims)*0.1)
            kernel[q].sigma2.assign(torch.ones(output_dims, input_dims)*0.1)
            kernel[q].rho.assign(torch.ones(output_dims)*0.1) 
            kernel[q].alpha.assign(torch.randn(output_dims))
        
        super().__init__(dataset, kernel, inference, mean, name)
        self.Q = Q
        self.gpr.likelihood.scale.assign(torch.ones(output_dims)*0.1)  # Initialize noise scale
    
    def init_parameters(self, method='BNSE', iters=500):
        """
        Estimate kernel parameters from the data set. The initialization can be done using three methods:
        - BNSE estimates the PSD via Bayesian non-parametris spectral estimation (Tobar 2018) and then selecting the greater Q peaks in the estimated spectrum, and use the peak's position, magnitude and width to initialize the mean, magnitude and variance of the kernel respectively.
        - LS is similar to BNSE but uses Lomb-Scargle to estimate the spectrum, which is much faster but may give poorer results.
        - SM fits independent Gaussian processes for each channel, each one with a spectral mixture kernel, and uses the fitted parameters as initial values for the multi-output kernel.
        In all cases the noise is initialized with 1/30 of the variance of each channel.
        Args:
            method (str): Method of estimation, such as BNSE, LS, or SM.
            iters (str): Number of iterations for initialization.
        """

        input_dims = self.dataset.get_input_dims()
        output_dims = self.dataset.get_output_dims()

        if not method.lower() in ['bnse', 'ls', 'sm']:
            raise ValueError("valid methods of estimation are BNSE, LS, and SM")

        if method.lower() == 'bnse':
            amplitudes, means, variances = self.dataset.get_bnse_estimation(self.Q, iters=iters)

        if len(amplitudes) == 0:
            logger.warning('{} could not find peaks for MOLRN'.format(method))
            return

        weight = np.zeros((output_dims, self.Q))
        for q in range(self.Q):
            mean = np.zeros((output_dims,input_dims[0]))
            variance = np.zeros((output_dims,input_dims[0]))
            for j in range(output_dims):
                if q < amplitudes[j].shape[0]:
                    weight[j,q] = amplitudes[j][q,:].mean()
                    mean[j,:] = means[j][q,:]
                    # maybe will have problems with higher input dimensions
                    variance[j,:] = variances[j][q,:] * (4 + 20 * (max(input_dims) - 1)) # 20
            self.gpr.kernel[q].mu1.assign(mean-1.)
            self.gpr.kernel[q].sigma1.assign(variance)
            self.gpr.kernel[q].mu2.assign(mean)
            self.gpr.kernel[q].sigma2.assign(variance)

            # normalize proportional to channels variances
        # for j, channel in enumerate(self.dataset):
        #     x, y = channel.get_train_data(transformed=True)
        #     if 0.0 < weight[j,:].sum():
        #         weight[j,:] = (np.sqrt(weight[j,:] / weight[j,:].sum() * y.var())) * 2
        # for q in range(self.Q):
        #     self.gpr.kernel[self.Q+q].alpha.assign(weight[:,q])
        # noise
        if isinstance(self.gpr.likelihood, GaussianLikelihood):
            _, Y = self.dataset.get_train_data(transformed=True)
            Y_std = [Y[j].std() for j in range(self.dataset.get_output_dims())]
            if self.gpr.likelihood.scale().ndim == 0:
                self.gpr.likelihood.scale.assign(torch.tensor(0.1))
            else:
                self.gpr.likelihood.scale.assign(Y_std)

    def single_channel_init(self, mu1, mu2, sigma1, sigma2, rho, alpha):
        """
        Initialize the multi-output kernel parameters using parameters obtained from single-channel regressions.
        Each output channel's parameters from its single-channel GP are used to set the corresponding parameters
        in the multi-output model's kernel components.

        Args:
            mu1 (torch.Tensor): Mean of the first spectral component, shape (output_dims, input_dims).
            mu2 (torch.Tensor): Mean of the second spectral component, shape (output_dims, input_dims).
            sigma1 (torch.Tensor): Variance of the first spectral component, shape (output_dims, input_dims).
            sigma2 (torch.Tensor): Variance of the second spectral component, shape (output_dims, input_dims).
            rho (torch.Tensor): Correlation parameter per output, shape (output_dims,).
            alpha (torch.Tensor): Amplitude scaling factor per output, shape (output_dims,).
        """
        input_dims = self.dataset.get_input_dims()[0]  # Assuming single input dimension per channel
        output_dims = self.dataset.get_output_dims()

        # Validate parameter shapes
        expected_shapes = {
            'mu1': (output_dims, input_dims),
            'mu2': (output_dims, input_dims),
            'sigma1': (output_dims, input_dims),
            'sigma2': (output_dims, input_dims),
            'rho': (output_dims,),
            'alpha': (output_dims,)
        }
        params = {'mu1': mu1, 'mu2': mu2, 'sigma1': sigma1, 'sigma2': sigma2, 'rho': rho, 'alpha': alpha}
        for name, param in params.items():
            if param.shape != expected_shapes[name]:
                raise ValueError(f"Invalid shape for {name}: expected {expected_shapes[name]}, got {param.shape}")

        # Assign parameters to each of the Q kernel components
        for q in range(self.Q):
            self.gpr.kernel[q].mu1.assign(mu1)
            self.gpr.kernel[q].mu2.assign(mu2)
            self.gpr.kernel[q].sigma1.assign(sigma1)
            self.gpr.kernel[q].sigma2.assign(sigma2)
            self.gpr.kernel[q].rho.assign(rho)
            self.gpr.kernel[q].alpha.assign(alpha)

        # Note: If you want to perform single-channel regressions within this method, you could add:
        # 1. For each output j, create a single-channel dataset (self.dataset.select_channels([j]))
        # 2. Train a single-channel GP with a spectral mixture kernel (e.g., using mogptk classes)
        # 3. Extract parameters and assign them as above
        # However, the current signature assumes parameters are precomputed externally.