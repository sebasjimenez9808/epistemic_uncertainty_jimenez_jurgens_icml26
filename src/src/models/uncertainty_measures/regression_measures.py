import torch
import numpy as np

from src.losses.nll import negative_log_likelihood


class UncertaintyMeasuresRegression:
    def __init__(self):
        self.aleatoric_uncertainty_loss_based = None
        self.epistemic_uncertainty_loss_based = None
        self.aleatoric_uncertainty_distance = None
        self.total_uncertainty_distance = None
        self.epistemic_uncertainty_distance = None
        self.mean_predictions = None
        self.aleatoric_uncertainty = None
        self.epistemic_uncertainty = None
        self.total_uncertainty = None
        self.aleatoric_uncertainty_entropy = None
        self.epistemic_uncertainty_entropy = None

    def calculate_uncertainties(
        self, predictions_mean: torch.Tensor, predictions_variance: torch.Tensor
    ):
        """
        Calculate the uncertainties for the regression model
        :param predictions_mean: tensor with the predictive mean of the model. Size of the tensor is predictite_samples
        of NeuralNetwork class
        :param predictions_variance: tensor with the predictive variance of the model. Size of the tensor is
        predictite_samples of NeuralNetwork class
        :return:
        """
        self.variance_decomposition_uncertainties(
            predictions_mean, predictions_variance
        )
        self.distances_based_uncertainties(predictions_mean, predictions_variance)
        self.loss_based_uncertainties(predictions_mean, predictions_variance)
        self.entropy_based_uncertainties(predictions_mean, predictions_variance)

    def variance_decomposition_uncertainties(
        self, predictions_mean: torch.Tensor, predictions_variance: torch.Tensor
    ):
        """
        Calculate the uncertainties for the regression model
        :param predictions_mean: tensor with the predictive mean of the model. Size of the tensor is predictite_samples
        of NeuralNetwork class
        :param predictions_variance: tensor with the predictive variance of the model. Size of the tensor is
        predictite_samples of NeuralNetwork class
        :return:
        """
        mean_vector = predictions_mean.squeeze().cpu().numpy()
        variance_vector = predictions_variance.squeeze().cpu().numpy()
        self.mean_predictions = np.mean(mean_vector, axis=0)
        self.aleatoric_uncertainty = np.mean(variance_vector, axis=0)
        self.epistemic_uncertainty = np.var(mean_vector, axis=0)
        self.total_uncertainty = self.epistemic_uncertainty + self.aleatoric_uncertainty

    def distances_based_uncertainties(
        self, predictions_mean: torch.Tensor, predictions_variance: torch.Tensor
    ):
        """
        Extract the min and max of the predictions mean and predictions var for each instance
        :param predictions_mean:
        :param predictions_variance:
        :return:
        """
        mean_vector = predictions_mean.squeeze().cpu().numpy()
        variance_vector = predictions_variance.squeeze().cpu().numpy()
        std_vector = np.sqrt(variance_vector)

        average_mean = np.mean(mean_vector, axis=0)
        average_variance = np.mean(variance_vector, axis=0)
        average_std = np.mean(std_vector, axis=0)

        mean_difference = np.abs(average_mean - mean_vector)
        squared_mean_difference = np.square(mean_difference)
        variance_square_difference = (
            average_variance
            + variance_vector
            - 2 * np.sqrt(average_variance) * np.sqrt(variance_vector)
        )
        std_diff_square = np.square(average_std - std_vector)

        self.epistemic_uncertainty_distance = np.mean(
            squared_mean_difference + std_diff_square, axis=0
        )
        self.total_uncertainty_distance = np.mean(
            squared_mean_difference + variance_vector, axis=0
        )
        self.aleatoric_uncertainty_distance = average_variance

    def entropy_based_uncertainties(
        self, predictions_mean: torch.Tensor, predictions_variance: torch.Tensor
    ):

        mean_vector = predictions_mean.squeeze().cpu().numpy()
        variance_vector = predictions_variance.squeeze().cpu().numpy()
        log_variance_vector = np.log(variance_vector)

        average_mean = np.mean(mean_vector, axis=0)
        average_variance = np.mean(variance_vector, axis=0)
        average_log_variance = np.mean(log_variance_vector, axis=0)
        average_square_mean = np.mean(np.square(mean_vector), axis=0)

        self.aleatoric_uncertainty_entropy = 0.5 * (
            1 + np.log(2 * np.pi) + average_log_variance
        )
        self.epistemic_uncertainty_entropy = 0.5 * (
            np.log(average_variance)
            - average_variance
            + (1 / average_variance) * (average_square_mean - np.square(average_mean))
        )
 
    def loss_based_uncertainties(
        self, predictions_mean: torch.Tensor, predictions_variance: torch.Tensor
    ):
        """
        Calculate the uncertainties for the regression model
        :param predictions_mean: tensor with the predictive mean of the model. Size of the tensor is predictite_samples
        of NeuralNetwork class
        :param predictions_variance: tensor with the predictive variance of the model. Size of the tensor is
        predictite_samples of NeuralNetwork class
        :return:
        """
        n_samples_per_instance = predictions_mean.shape[0]
        mean_vector = predictions_mean.squeeze().cpu().numpy()
        variance_vector = predictions_variance.squeeze().cpu().numpy()

        # for each element in mean vector calculate de log likeliihood with the rest
        epistemic_uncertainties = []
        aleatoric_uncertainties = []

        for index_instance in range(mean_vector.shape[1]):
            predictions = torch.stack(
                [
                    torch.tensor(mean_vector[:, index_instance]),
                    torch.log(torch.tensor(variance_vector[:, index_instance])),
                ],
                dim=1,
            )
            predictions_label = torch.tensor(mean_vector[:, index_instance]).view(-1, 1)
            expanded_labels = predictions_label.expand(
                mean_vector.shape[0], mean_vector.shape[0]
            )

            nll_same = negative_log_likelihood(
                predictions=predictions, y=expanded_labels, return_vector=True
            )

            diag_elements = nll_same.diagonal().view(1, n_samples_per_instance)

            difference = nll_same - diag_elements

            difference_mean_by_label = torch.mean(difference, dim=0)

            difference_mean_by_prediction = torch.mean(difference_mean_by_label).item()

            epistemic_uncertainties.append(difference_mean_by_prediction)
            aleatoric_uncertainties.append(torch.mean(diag_elements).item())

        self.epistemic_uncertainty_loss_based = np.array(epistemic_uncertainties)
        self.aleatoric_uncertainty_loss_based = np.array(aleatoric_uncertainties)
