import gpytorch


class GPMLLLoss:
    """
    A callable 'factory' class that builds a gpytorch.mlls.MarginalLogLikelihood
    for a given GP model + likelihood, based on the specified 'method' (e.g. 'elbo').

    Usage:
        loss_factory = GPMLLFactory(method="elbo", num_data=200)
        # Then in your HeteroscedasticGPRegressor:
        mll = loss_factory(likelihood, model)
    """

    def __init__(self, method: str = "elbo", **kwargs):
        """
        Parameters
        ----------
        method : str, optional
            Which MLL approach to use. One of {'elbo', 'exact', 'predictive'}.
        **kwargs : dict
            Additional parameters, e.g. 'num_data', 'num_samples', etc.
            These will be used when building the MLL.
        """
        self.method = method
        self.kwargs = kwargs

    def __call__(self, likelihood, model, **override_kwargs):
        """
        When invoked, produce the MLL object, merging any override_kwargs with self.kwargs.

        Parameters
        ----------
        likelihood : gpytorch.likelihoods.Likelihood
            The likelihood to wrap.
        model : gpytorch.models.ApproximateGP or similar
            The GP model instance.
        **override_kwargs : dict
            If the calling site provides additional arguments (e.g., 'num_data' at runtime),
            we override or supplement self.kwargs with them.

        Returns
        -------
        gpytorch.mlls.MarginalLogLikelihood
            The appropriate MLL object built with the specified method.
        """
        # Merge self.kwargs with any override arguments from the call site
        merged_args = {**self.kwargs, **override_kwargs}

        # For convenience
        method = self.method.lower()

        if method == "elbo":
            mll = gpytorch.mlls.VariationalELBO(
                likelihood, model, num_data=merged_args.get("num_data", 100)
            )
        elif method == "exact":
            mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        elif method == "predictive":
            mll = gpytorch.mlls.PredictiveLogLikelihood(
                likelihood, model, num_samples=merged_args.get("num_samples", 10)
            )
        else:
            raise ValueError(
                f"Unknown MLL method '{self.method}'. "
                "Choose from ['elbo', 'exact', 'predictive']"
            )

        return mll
