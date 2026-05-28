import torch
import torch.nn as nn


def negative_log_likelihood(
    predictions: torch.Tensor,
    y: torch.Tensor,
    beta: float = 0,
    return_vector: bool = False,
):
    """
    Negative log likelihood for a Gaussian output with parameters:
      predictions[:,0] => mean
      predictions[:,1] => 'variance' parameter (or log-variance depending on usage)

    Parameters
    ----------
    predictions : torch.Tensor
        shape [batch_size, 2], predictions[:,0] is mean, predictions[:,1] is 'variance' or log-variance
    y : torch.Tensor
        shape [batch_size] or [batch_size,1] for labels
    beta : float
        if > 0, apply weighting by (variance.detach()**beta)
    return_vector : bool
        if True, return the vector of losses for each instance, else return mean

    Returns
    -------
    torch.Tensor
        scalar or vector of negative log-likelihood values
    """
    # If y has shape [B,1], squeeze out the last dimension
    if y.dim() == 2 and y.size(1) == 1:
        y = y.squeeze(1)  # shape [B]

    mean = predictions[:, 0]
    variance = predictions[:, 1]

    neg_log_likelihood = 0.5 * torch.exp(-variance) * (mean - y) ** 2 + 0.5 * variance

    if beta > 0:
        neg_log_likelihood = neg_log_likelihood * (variance.detach() ** beta)

    if return_vector:
        return neg_log_likelihood

    return neg_log_likelihood.mean()


def negative_log_likelihood_vector(predictions, y, beta: float = 0):
    """
    :param y: labels
    :param predictions: ([mean1, mean2, ...], [std1, std2, ...])
    :return:
    """
    neg_log_likelihood = 0.5 * torch.exp(-predictions[:, 1]) * torch.pow((
            predictions[:, 0] - y.squeeze(1)), 2) + 0.5 * predictions[:, 1] + 0.5 * predictions[:, 1]

    if beta > 0:
        neg_log_likelihood = neg_log_likelihood * predictions[:, 1].detach() ** beta
    return neg_log_likelihood

def mean_squared_error(predictions, y):
    """
    Mean squared error for a Gaussian output with parameters:
      predictions[:,0] => mean
      predictions[:,1] => 'variance' parameter (or log-variance depending on usage)

    Parameters
    ----------
    predictions : torch.Tensor
        shape [batch_size, 2], predictions[:,0] is mean, predictions[:,1] is 'variance' or log-variance
    y : torch.Tensor
        shape [batch_size] or [batch_size,1] for labels

    Returns
    -------
    torch.Tensor
        scalar or vector of mean squared error values
    """
    # If y has shape [B,1], squeeze out the last dimension
    if y.dim() == 2 and y.size(1) == 1:
        y = y.squeeze(1)  # shape [B]

    mean = predictions[:, 0]
    mse = (mean - y) ** 2

    return mse.mean()

def binary_loss(
        predictions: torch.Tensor,
        y: torch.Tensor,
        beta: float = 0,
        return_vector: bool = False,
):
    """
        Binary cross-entropy loss for a Bernoulli output with parameters:
          predictions[:,0] => logit for class 1
    """
    if y.dim() == 2 and y.size(1) == 1:
        y = y.squeeze(1)

    logits = predictions[:, 0]
    bce_loss = nn.BCEWithLogitsLoss(reduction='none')
    #bce_loss = nn.BCELoss(reduction="none")
    loss = bce_loss(logits, y)

    if return_vector:
        return loss
    return loss.mean()

def binary_loss_vector(
        predictions: torch.Tensor,
        y: torch.Tensor,
        beta: float = 0):
    """
        Binary cross-entropy loss for a Bernoulli output with parameters:
        predictions[:,0] => logit for class
        returns a vector of binary cross-entropy loss
    """
    if y.dim() == 2 and y.size(1) == 1:
        y = y.squeeze(1)

    logits = predictions[:, 0]
    bce_loss = nn.BCEWithLogitsLoss(reduction='none')
    loss = bce_loss(logits, y)
    return loss

